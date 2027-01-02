/* TheraPy PWA client — vanilla WebRTC against SmallWebRTCTransport.
 *
 * Voice and text share one conversation: mic audio flows over the peer
 * connection; typed turns and transcripts flow over the "chat" data channel.
 * The speaker control owns reply audio for both voice and typed turns. Typed
 * sends replay its current value before user_text so text never mutes replies.
 * Local mute remains instant; the existing voice_replies wire shape is stable.
 */

const $ = (id) => document.getElementById(id);
const chat = $("chat");
const status = $("status");
const botAudio = $("bot-audio");
const workspace = $("model-workspace");
$("model-subtitle").textContent = I18n.t("sharedMemorySubtitle");
const moreButton = $("more");

const TRANSPORT_PROBE_ENUMS = Object.freeze({
  ice_state: new Set([
    "new", "checking", "connected", "completed", "disconnected", "failed",
    "closed", "other",
  ]),
  dtls_state: new Set([
    "new", "connecting", "connected", "closed", "failed", "none", "other",
  ]),
  sctp_state: new Set(["connecting", "connected", "closed", "none", "other"]),
  data_channel_state: new Set([
    "connecting", "open", "closing", "closed", "none", "other",
  ]),
  local_candidate_type: new Set([
    "host", "srflx", "prflx", "relay", "none", "other",
  ]),
  relay_protocol: new Set(["udp", "tcp", "tls", "none", "other"]),
});

const CAPTURE_BACKEND_ENUMS = {
  capture_producer: new Set(["native-marked", "render"]),
  capture_reason: new Set([
    "pinned", "missing_mstp", "missing_generator", "missing_audio_data",
    "missing_worker", "missing_worklet", "construction_failed", "worklet_unavailable",
    "attach_failed", "resume_failed", "startup_timeout", "worker_failed", "producer_fault",
  ]),
  capture_ua_ch: new Set(["present", "missing"]),
};

const telemetry = (() => {
  const ENDPOINT = "/api/telemetry/client";
  const MAX_EVENTS = 50;
  const BATCH_SIZE = 20;
  const MAX_AGE_MS = 24 * 60 * 60 * 1000;
  const EVENT_NAMES = new Set([
    "media_permission", "signaling_state", "ice_state", "data_channel_state",
    "peer_state", "transcript_echo_timeout", "playback_failure", "disconnect",
    "webrtc_sample", "sw_lifecycle", "shell_fetch", "cache_fallback",
    "cache_recovery", "push_lifecycle", "transport_state", "transport_probe",
    "audio_turn_undelivered", "audio_capture_graph", "audio_capture_backend",
    "audio_capture_dropout", "client_ttfa", "voice_turn_check",
  ]);
  const OUTCOMES = new Set([
    "success", "error", "timeout", "fallback", "recovered", "denied",
    "granted", "received", "shown", "clicked", "connected", "disconnected",
    "failed", "installed", "activated", "refreshed", "deactivated",
    "auto_healed", "auto_heal_failed", "permission_default",
    "permission_denied", "granted_no_sub", "foreign_key",
    "offline", "connecting", "degraded", "healthy",
    // A turn that never became a recording at all, which is not the same as one
    // that was recorded and could not be sent. Undeclared here for weeks while
    // being sent from `finishAudioTurnCapture`, so it was rewritten to
    // "success" below and the loss counted as its own opposite.
    "not_recorded",
  ]);
  const NUMBER_FIELDS = {
    duration_ms: [0, 600000, false],
    rtt_ms: [0, 60000, false],
    jitter_ms: [0, 10000, false],
    packet_loss_ratio: [0, 1, false],
    bitrate_kbps: [0, 1000000, false],
    bytes_delta: [0, 10000000000, true],
    concealed_samples: [0, 1000000000, true],
    dropped_events: [0, 10000, true],
  };
  const CANDIDATE_TYPES = new Set(["relay", "host", "srflx"]);
  const randomHex = (byteLength) => {
    const bytes = new Uint8Array(byteLength);
    do crypto.getRandomValues(bytes); while (bytes.every((byte) => byte === 0));
    return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  };
  const traceparent = `00-${randomHex(16)}-${randomHex(8)}-01`;
  let queue = [];
  let droppedEvents = 0;
  let enabled = null;
  let flushing = null;
  // After a refusal the next batch waits: a failed flush keeps its batch, and
  // re-offering it at once turned one 429 into ~190 posts a second.
  const MAX_RETRY_DELAY_MS = 60000;
  let refusals = 0;
  let retryAt = 0;
  let retryTimer = null;

  function waitBeforeRetrying(response) {
    refusals += 1;
    const asked = Number(response?.headers?.get("Retry-After"));
    const delay = Number.isFinite(asked) && asked > 0
      ? Math.min(MAX_RETRY_DELAY_MS, asked * 1000)
      : Math.min(MAX_RETRY_DELAY_MS, 1000 * 2 ** (refusals - 1));
    retryAt = Date.now() + delay;
    clearTimeout(retryTimer);
    retryTimer = setTimeout(() => { retryTimer = null; void flush(); }, delay);
  }

  // Only bounded schema fields cross this privacy boundary; all other input is ignored.
  function sanitize(raw) {
    if (!raw || typeof raw !== "object" || !EVENT_NAMES.has(raw.name)) return null;
    // An outcome that is present but undeclared is a bug in the caller, and
    // "success" is the worst available guess at what it meant: it files a
    // report of something going wrong as a report of it going right, which is
    // the one reading that can never be recovered downstream. Refuse it here
    // and let `enqueue` count the loss.
    //
    // An outcome that is simply ABSENT is a different case and still defaults.
    // The schema declares `outcome ... = "success"`, so omitting it is legal
    // and means what it says; dropping those would break callers relying on a
    // documented default rather than catching a mistake.
    if (raw.outcome !== undefined && !OUTCOMES.has(raw.outcome)) return null;
    const event = {
      name: raw.name,
      outcome: OUTCOMES.has(raw.outcome) ? raw.outcome : "success",
    };
    for (const [field, [minimum, maximum, integer]] of Object.entries(NUMBER_FIELDS)) {
      const value = raw[field];
      if (typeof value !== "number" || !Number.isFinite(value)) continue;
      if (value < minimum || value > maximum || (integer && !Number.isInteger(value))) continue;
      event[field] = value;
    }
    if (CANDIDATE_TYPES.has(raw.candidate_type)) {
      event.candidate_type = raw.candidate_type;
    }
    for (const [field, values] of Object.entries(TRANSPORT_PROBE_ENUMS)) {
      if (values.has(raw[field])) event[field] = raw[field];
    }
    if (raw.name === "voice_turn_check") {
      if (!["model", "legacy", "timeout", "offline", "abort", "unavailable", "error", "circuit_open"]
        .includes(raw.provenance)) return null;
      event.provenance = raw.provenance;
    }
    if (raw.name === "audio_capture_dropout") {
      const count = raw.dropout_count;
      if (event.outcome !== "success" || !Number.isInteger(count) || count < 1 || count > 10_000) return null;
      event.dropout_count = count;
    }
    if (raw.name === "audio_capture_backend") {
      for (const [field, values] of Object.entries(CAPTURE_BACKEND_ENUMS)) {
        if (values.has(raw[field])) event[field] = raw[field];
      }
      for (const field of ["track_rate_hz", "context_rate_hz"]) {
        const value = raw[field];
        if (Number.isInteger(value) && value >= 8000 && value <= 192000) event[field] = value;
      }
    }
    return event;
  }

  function attachDroppedEvents(event) {
    if (!droppedEvents) return;
    const available = 10000 - (event.dropped_events || 0);
    const attached = Math.min(available, droppedEvents);
    if (attached > 0) {
      event.dropped_events = (event.dropped_events || 0) + attached;
      droppedEvents -= attached;
    }
  }

  function enqueue(raw) {
    if (enabled === false) return false;
    const event = sanitize(raw);
    if (!event) {
      // A caller that named one of our events and then mislabelled it has lost
      // a real observation, and that loss must not be silent -- `dropped_events`
      // is exactly the channel for saying so, and it rides out on the next
      // event. An unrecognised NAME is not counted: it was never one of ours,
      // and counting it would let anything on the page inflate the figure.
      if (raw && typeof raw === "object" && EVENT_NAMES.has(raw.name)) {
        droppedEvents += 1;
      }
      return false;
    }
    if (queue.length === MAX_EVENTS) {
      const dropped = queue.shift();
      droppedEvents += 1 + (dropped.event.dropped_events || 0);
    }
    attachDroppedEvents(event);
    queue.push({ event, queuedAt: Date.now() });
    if (queue.length >= BATCH_SIZE) void flush();
    return true;
  }

  function expireOldEvents() {
    const oldest = Date.now() - MAX_AGE_MS;
    queue = queue.filter((entry) => {
      if (entry.queuedAt >= oldest) return true;
      droppedEvents += 1 + (entry.event.dropped_events || 0);
      return false;
    });
  }

  async function flush() {
    if (enabled === false) return null;
    if (flushing) return flushing;
    if (Date.now() < retryAt) return null;
    expireOldEvents();
    if (!queue.length) return null;
    const entries = queue.slice(0, BATCH_SIZE);
    const request = (async () => {
      try {
        const response = await fetch(ENDPOINT, {
          method: "POST",
          headers: { "Content-Type": "application/json", traceparent },
          body: JSON.stringify({
            schema_version: 1,
            events: entries.map((entry) => entry.event),
          }),
          keepalive: true,
        });
        if (response.status === 404) {
          enabled = false;
          queue = [];
          droppedEvents = 0;
          return response.status;
        }
        if (!response.ok) {
          waitBeforeRetrying(response);
          return response.status;
        }
        enabled = true;
        refusals = 0;
        retryAt = 0;
        const sent = new Set(entries);
        queue = queue.filter((entry) => !sent.has(entry));
        return response.status;
      } catch {
        waitBeforeRetrying(null);
        return null;
      }
    })();
    flushing = request;
    try {
      return await request;
    } finally {
      flushing = null;
      if (enabled !== false && queue.length >= BATCH_SIZE) void flush();
    }
  }

  return Object.freeze({
    enqueue,
    flush,
    get size() { return queue.length; },
    get traceparent() { return traceparent; },
  });
})();

window.telemetry = telemetry;
botAudio.addEventListener("error", () => {
  telemetry.enqueue({ name: "playback_failure", outcome: "error" });
});
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") void telemetry.flush();
});
navigator.serviceWorker?.addEventListener("message", (event) => {
  if (event.data?.type === "telemetry") telemetry.enqueue(event.data.event);
  if (location.pathname !== "/") return;
  const { type, hash, jobId } = event.data || {};
  let route;
  if (type === "push_test_confirmed") route = "#check-ins?test=confirmed";
  else if (type === "open_answer" && typeof hash === "string" && hash.startsWith("#session/")) route = hash;
  else if (type === "open_hash" && typeof hash === "string" && /^#[^\s]{1,512}$/.test(hash)) {
    route = hash === "#check-ins" && jobId ? `#check-ins?job=${encodeURIComponent(jobId)}` : hash;
  } else return;
  pendingModelJobId = route === "#model" ? jobId : null;
  // Save the whole destination in the URL before acknowledging, even behind sign-in.
  if (location.hash === route) window.dispatchEvent(new HashChangeEvent("hashchange"));
  else location.hash = route;
  event.ports?.[0]?.postMessage(route === "#model" ? route : true);
});

const NODE_TYPES = [
  "identity_fact", "value", "goal", "pattern", "preference", "thread",
  "person", "strength", "strategy", "thought_record", "boundary",
];
const EDGE_TYPES = [
  "involves", "triggers", "soothes", "works_for", "failed_for", "supports",
  "conflicts_with", "instance_of", "about",
];
const CLAIM_STATUSES = [
  "observation", "proposed", "confirmed", "rejected", "superseded",
  "needs_revalidation",
];
let graphPayload = { nodes: [], edges: [], boundaries: [], pending_insights: [] };

let captureRuntime = null;
let voiceOutbox = null;
let captureRecoveryStore = null;
let nativeGesture = null;
let externalNativeId = null;
let failedExternalNative = null;
let workletDockLoaded = null;
const nativeRows = new Map();
// The released native turn the turn state says is being sent.
let sendingNativeTurn = null;
// Pending bubbles of released turns that wait for their conversation's name before publishing.
const waitingAudioTurnBubbles = new Map();
let pc = null;
let channel = null;
let activeChannel = null;
let micTrack = null;
let micSender = null;
let micSenderRoute = null;
let micInputPolicyLease = 0;
let peerConnectionId = null;
let resumableSessionId = null;
let speakerOverride = true; // sole source of truth for reply audio
let openSessionId = null; // the conversation on screen, read-only or live
let historyLoaded = false; // initial transcript rendered for the current connection
let conversationViewGeneration = 0; // fences awaited status reads to this transcript
let conversationOwnershipToken = crypto.randomUUID(); // stable across render-only resets
// The owner asked for a blank conversation and nothing has named it yet. Held
// because there is nothing else to hold: an empty conversation is not stored,
// so it has no id to reconnect by, and without this a dropped channel reaches
// for `resumableSessionId` and hands them back the one they just left.
let freshConversationWanted = false;
// The conversation "New conversation" was asked for from, until an offer has said so.
let conversationLeftForNew = null;
let pushToTalk = true; // transient halo gestures gate the mic; hands-free leaves it open
let voiceInputRequested = false;
let connectionAttempt = null;
let disconnectAttempt = null;
let connectionAttemptSequence = 0;
const offerClientId = crypto.randomUUID();
let conversationSwitchSequence = 0;
let conversationReadSequence = 0;
let conversationIntentSequence = 0;
// Everything typed while there was nowhere to send it, in the order it was
// written. A single slot would accept the second sentence and deliver only one
// of them, which the owner discovers by re-reading the transcript later.
const queuedMessages = [];
let micLevelStop = null; // releases whatever the running meter opened
let micLevelFrame = null;
const pendingTypedEchoes = [];
const intentionalConnections = new WeakSet();
const disconnectedConnections = new WeakSet();
const statsStates = new WeakMap();
const candidateDispatchers = new WeakMap();

setInterval(() => {
  if (pc?.connectionState === "connected") void telemetry.flush();
}, 30000);

// Reply language: "" = auto, or a pinned es/en/pt. Persists across
// visits and is re-sent on every connect — the server holds the live state.
const langSelect = $("lang");
function loadReplyLanguage() {
  langSelect.value = window.AccountPrefs.get("replyLanguage") || "";
}
loadReplyLanguage();
document.addEventListener("therapy:account-changed", loadReplyLanguage);

function sendReplyLanguage() {
  if (!isActiveChannel()) return;
  channel.send(JSON.stringify({
    type: "reply_language",
    language: langSelect.value || null,
    app_language: I18n.locale(),
  }));
}

langSelect.addEventListener("change", () => {
  window.AccountPrefs.set("replyLanguage", langSelect.value);
  sendReplyLanguage();
});

// Conversation style: the account's, held by the server and never stored on
// the device, which another account may share. null until the server says.
const CONVERSATION_STYLE_LABELS = {
  standard: ["conversationStyleStandard", "conversationStyleStandardDesc"],
  short_clear: ["conversationStyleShortClear", "conversationStyleShortClearDesc"],
  to_the_point: ["conversationStyleToThePoint", "conversationStyleToThePointDesc"],
};
let conversationStyle = null;
let conversationStyleUserSet = false;
let confirmedConversationStyleUserSet = false;
let confirmedConversationStyle = null;
let conversationStyleRevision = 0;
let conversationStylePending = 0;
let conversationStyleWrites = Promise.resolve();

async function loadConversationStyle() {
  const revision = conversationStyleRevision;
  try {
    const settingsRevision = window.ConversationSettings.revision();
    const data = await api("/api/preferences");
    window.ConversationSettings.accept(data, settingsRevision);
    const { conversation_style: style, conversation_style_user_set: explicit } = data;
    // A choice made while this was in flight is newer than its answer.
    if (revision !== conversationStyleRevision) return;
    if (!Object.hasOwn(CONVERSATION_STYLE_LABELS, style)) return;
    confirmedConversationStyle = style;
    conversationStyle = style;
    conversationStyleUserSet = confirmedConversationStyleUserSet = explicit ?? style !== "standard";
  } catch {
    // The row stays blank rather than claiming a style the server never named.
  }
}

// Only a style the server has stored: the call re-reads it from there.
function sendConversationStyle() {
  if (confirmedConversationStyle === null || !isActiveChannel()) return;
  channel.send(JSON.stringify({ type: "conversation_style", style: confirmedConversationStyle }));
}

function chooseConversationStyle(style) {
  if (style === conversationStyle && conversationStyleUserSet) return conversationStyleWrites;
  conversationStyleUserSet = true;
  conversationStyle = style;
  const revision = ++conversationStyleRevision;
  conversationStylePending += 1;
  // One write at a time, so the server ends on the last choice.
  conversationStyleWrites = conversationStyleWrites.then(async () => {
    try {
      const stored = await api("/api/preferences/conversation-style", {
        method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ style }),
      });
      confirmedConversationStyle = stored.conversation_style;
      confirmedConversationStyleUserSet = stored.conversation_style_user_set ?? true;
      if (revision === conversationStyleRevision) conversationStyleUserSet = confirmedConversationStyleUserSet;
      if (revision === conversationStyleRevision) sendConversationStyle();
    } catch (error) {
      console.error("[conversation style update failed]", error);
      if (revision === conversationStyleRevision) {
        conversationStyle = confirmedConversationStyle;
        conversationStyleUserSet = confirmedConversationStyleUserSet;
      }
      Toast.show({ message: I18n.t("requestFailed"), duration: 6000, noticeKey: "request-failed" });
    } finally {
      conversationStylePending -= 1;
    }
  });
  return conversationStyleWrites;
}

function setStatus(text, state = "idle") {
  status.textContent = text;
  status.dataset.state = state;
}

// Every language shows as its full name, the three reply languages included —
// the owner asked for names throughout, over the old split that kept es/en/pt as
// bare codes. The name is resolved in the app's own UI locale, so a Spanish
// interface reads "francés", not "French"; the resolver is rebuilt whenever that
// locale changes under it.
let languageDisplayNames;
let displayNamesLocale;

function languageLabel(code) {
  const raw = typeof code === "string" ? code.trim() : "";
  if (!raw) return "";
  const base = raw.toLowerCase().split(/[-_]/)[0];
  try {
    const uiLocale = I18n.locale();
    if (displayNamesLocale !== uiLocale) {
      languageDisplayNames = new Intl.DisplayNames(uiLocale, { type: "language" });
      displayNamesLocale = uiLocale;
    }
    const name = languageDisplayNames.of(base);
    if (name && name.toLowerCase() !== base) return name;
  } catch { /* Intl.DisplayNames unavailable — fall back to the code */ }
  return base.toUpperCase();
}

// The newest conversation still *open* — unfinalized, with words in it — for
// arrival to return to. An accepted recording awaiting transcription already
// counts as words here. Gate 6 is narrow and load-bearing: a finalized session
// is never auto-opened at launch (§5.6). The resume window is the server's, so
// an unfinalized session that has aged out of it is no longer "resumable", yet
// it is still where the owner was — reading it beats blanking over it. A
// finalized session, by contrast, is a closed chapter and stays in the list
// until the owner taps it. Empty sessions (a connect that dropped before a word)
// are skipped — a blank transcript is no better than a blank home. Nothing open,
// or offline: null, so arrival lands on the empty home rather than throwing.
async function mostRecentOpenConversation() {
  try {
    const { sessions } = await api("/api/sessions");
    const open = (sessions || []).find(
      (session) => session.ended_at === null
        && ((session.turn_count ?? 0) > 0 || (session.voice_intake_count ?? 0) > 0),
    );
    return open ? String(open.id) : null;
  } catch {
    return null;
  }
}

// Resuming must not look like starting fresh — label the button by what
// connecting will actually do (the server decides via the resume window).
const arrivalPatience = Reconnect.patience();

async function refreshConnectLabel({ autoResume = false } = {}) {
  const switchSequence = conversationSwitchSequence;
  try {
    const state = autoResume ? await fetchTranscriptTail("/api/resumable", {arrival: true})
      : await api("/api/resumable");
    if (switchSequence !== conversationSwitchSequence) return;
    resumableSessionId = typeof state.session_id === "string" && !window.Sessions?.isEnding(state.session_id)
      ? state.session_id : null;
    $("connect").textContent = resumableSessionId
      ? I18n.t("resumeConversationLabel")
      : I18n.t("startConversationLabel");
    if (autoResume && openSessionId === null) {
      // An older server only knows the resume label. It still needs the list fallback.
      const landing = state.landing;
      const sessionId = landing === undefined ? resumableSessionId ?? await mostRecentOpenConversation()
        : landing?.session?.ended_at === null || landing?.session?.id === resumableSessionId
          ? landing?.session?.id ?? null : null;
      if (switchSequence !== conversationSwitchSequence || openSessionId !== null
          || freshConversationWanted || connectionAttempt) return;
      if (sessionId && !window.Sessions?.isEnding(sessionId)) {
        await readConversation(sessionId, { landing });
      }
      if (!sessionId) {
        // On a blank home give an immediate reconnect first claim, then deliver off-screen.
        setTimeout(() => {
          if (!openSessionId && !connectionAttempt && !pc) releaseVoiceReconnectWait();
        }, CHANNEL_OPEN_GRACE_MS);
      }
      if (Array.isArray(state.previous) && switchSequence === conversationSwitchSequence
          && (!sessionId || openSessionId === sessionId)) {
        void cacheAfterUnlock(landing, cache => cache.warm(state.previous, sessionId));
      }
    }
  } catch (error) {
    if (!Reconnect.mayPass(error)) {
      if (autoResume && (error.status === 423 || error.status === 401)) arrivalPending = true;
      return;
    }
    console.error("[resumable session probe failed]", error);
    telemetry.enqueue({ name: "signaling_state", outcome: "error" });
    // Only a label waits on it. Opening the app waits on it for the conversation to land in.
    if (!autoResume) return;
    const untouched = () => switchSequence === conversationSwitchSequence && openSessionId === null
      && !freshConversationWanted && !connectionAttempt && !pc;
    if (!untouched()) return;
    const told = arrivalPatience.failed(() => { if (untouched()) void refreshConnectLabel({ autoResume }); });
    if (told && navigator.onLine) {
      const message = I18n.t("connectionFailed");
      setStatus(message, "mic-off");
      Toast.show({
        message, duration: 6000, noticeKey: "connection-failed",
      });
    }
  }
}

// Loading a conversation used to show nothing at all. Skeletons stand in for
// the transcript's shape until it arrives; the ring is put in `connecting` at
// the same time so presence and content tell one story rather than two.
function showTranscriptSkeleton(count = 3) {
  const frame = document.createDocumentFragment();
  const marker = document.createElement("div");
  marker.className = "transcript-loading";
  marker.setAttribute("aria-hidden", "true");
  for (let index = 0; index < count; index += 1) {
    const bubble = document.createElement("div");
    bubble.className = `msg-skeleton ${index % 2 ? "user" : "assistant"}`;
    marker.appendChild(bubble);
  }
  frame.appendChild(marker);
  chat.appendChild(frame);
  // One polite announcement, not four empty bubbles.
  chat.setAttribute("aria-busy", "true");
  announceTranscript("loadingConversation");
}

function announceTranscript(key) {
  const region = $("transcript-status");
  if (region) region.textContent = key ? I18n.t(key) : "";
}

function removeTranscriptSkeleton() {
  chat.querySelector(".transcript-loading")?.remove();
  chat.removeAttribute("aria-busy");
  announceTranscript("");
}

// Arrival is a cross-fade, not a cut: the skeleton leaves the flow instantly
// and fades out over the real bubbles painting underneath. Matching geometry
// is what makes that read as one movement instead of a swap.
function clearTranscriptSkeleton() {
  const marker = chat.querySelector(".transcript-loading");
  chat.removeAttribute("aria-busy");
  announceTranscript("");
  if (!marker) return;
  if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
    marker.remove();
    return;
  }
  marker.classList.add("leaving");
  chat.classList.add("hydrating");
  const settle = () => {
    marker.remove();
    chat.classList.remove("hydrating");
  };
  marker.addEventListener("transitionend", settle, { once: true });
  // An interrupted transition never fires the event; don't strand the overlay.
  setTimeout(settle, 600);
}

// A failed load must not leave a dead grey list pulsing forever.
function showTranscriptRetry(onRetry) {
  removeTranscriptSkeleton();
  const row = document.createElement("div");
  row.className = "transcript-retry";
  row.append(textElement("p", I18n.t("couldNotLoad")));
  row.append(actionButton(I18n.t("retry"), () => {
    row.remove();
    onRetry();
  }, "primary"));
  chat.appendChild(row);
}

// Language is shown only when it *changes*, as a divider — a tag on every
// bubble repeated the same word down the whole screen and said nothing.
let renderedLanguage = "";

/* The conversation on screen, and the one place that says so.
 *
 * The welcome portrait owns the home screen and stands down the moment there is
 * a conversation to read — live or merely reopened, because reading one fills
 * the screen exactly as talking does. Keying the collapse to this rather than to
 * a live peer is what stops a read-only open from leaving the portrait over the
 * transcript, and stops a reconnect — which tears the peer down and builds it
 * back — from flashing the portrait open and shut between attempts.
 */
function queuedMessageBelongsToOpenSession(entry) {
  if (entry.sessionId !== null) return entry.sessionId === openSessionId;
  return entry.ownershipToken === conversationOwnershipToken;
}

function drawQueuedMessagesForOpenSession() {
  for (const element of chat.querySelectorAll(".msg.user[data-queued]")) {
    element.remove();
  }
  for (const entry of queuedMessages) {
    if (queuedMessageBelongsToOpenSession(entry)) {
      entry.bubble = drawQueuedMessage(entry.text);
    } else {
      entry.bubble = null;
    }
  }
}

function restoreUndeliverableQueuedText(texts) {
  const items = (Array.isArray(texts) ? texts : [texts]).filter(Boolean);
  if (!items.length) return;
  const input = $("text");
  if (!input) return;
  const existing = input.value;
  input.value = existing ? `${existing} ${items.join(" ")}` : items.join(" ");
  if (window.VoiceDock?.startTyping) window.VoiceDock.startTyping({ focus: false });
  else $("composer")?.classList.add("typing");
}

function abandonOrphanedQueuedMessages() {
  const restored = [];
  for (let index = queuedMessages.length - 1; index >= 0; index -= 1) {
    const entry = queuedMessages[index];
    if (entry.sessionId !== null || entry.ownershipToken === conversationOwnershipToken) {
      continue;
    }
    queuedMessages.splice(index, 1);
    if (entry.bubble?.isConnected) entry.bubble.remove();
    restored.unshift(entry.text);
  }
  restoreUndeliverableQueuedText(restored);
}

let pendingReplacementSessionId = null;
let pendingReplacementPeerId = null;

function setConversationOwnershipToken(nextToken) {
  if (!nextToken || nextToken === conversationOwnershipToken) return;
  conversationOwnershipToken = nextToken;
  pendingReplacementSessionId = null;
  pendingReplacementPeerId = null;
  abandonOrphanedQueuedMessages();
}

function abandonRehomedQueuedMessages() {
  pendingReplacementSessionId = null;
  pendingReplacementPeerId = null;
  const restored = [];
  for (let index = queuedMessages.length - 1; index >= 0; index -= 1) {
    const entry = queuedMessages[index];
    if (entry.sessionId !== null || !entry.rehomedFrom) continue;
    queuedMessages.splice(index, 1);
    if (entry.bubble?.isConnected) entry.bubble.remove();
    restored.unshift(entry.text);
  }
  restoreUndeliverableQueuedText(restored);
}

function backfillQueuedMessageSessionId(sessionId) {
  pendingReplacementSessionId = null;
  pendingReplacementPeerId = null;
  for (const entry of queuedMessages) {
    if (entry.sessionId === null && entry.ownershipToken === conversationOwnershipToken) {
      entry.sessionId = sessionId;
      entry.rehomedFrom = null;
    }
  }
}

function clearQueuedMessagesForEnd(screenSessionId, screenToken, finalizedSessionId) {
  for (let index = queuedMessages.length - 1; index >= 0; index -= 1) {
    const entry = queuedMessages[index];
    const onScreen = entry.sessionId !== null
      ? entry.sessionId === screenSessionId
      : entry.ownershipToken === screenToken;
    const isFinalized = finalizedSessionId !== null && entry.sessionId === finalizedSessionId;
    if (onScreen || isFinalized) {
      queuedMessages.splice(index, 1);
      if (entry.bubble?.isConnected) entry.bubble.remove();
    }
  }
}

function rehomeQueuedMessages(fromSessionId, toSessionId, replacementPeerId = null) {
  if (!fromSessionId || fromSessionId === toSessionId) return;
  pendingReplacementSessionId = toSessionId === null ? fromSessionId : null;
  pendingReplacementPeerId = toSessionId === null ? replacementPeerId : null;
  for (const entry of queuedMessages) {
    if (entry.sessionId === fromSessionId) {
      entry.sessionId = toSessionId;
      entry.ownershipToken = conversationOwnershipToken;
      entry.rehomedFrom = toSessionId === null ? fromSessionId : null;
    }
  }
}

function setOpenSession(sessionId) {
  const nextSessionId = sessionId || null;
  if (openSessionId !== nextSessionId) {
    if (openSessionId !== null) {
      stopHiddenReplyRead();
      pendingSpokenReplies.clear();
      window.Companion?.releasePlayback?.();
      owedArchivedReplyQueue.length = 0;
      queuedArchivedReplyKeys.clear();
    }
    if (openSessionId !== null) clearTransientLiveSpeaking();
    for (const turnId of durableVoiceNotices.keys()) clearDurableVoiceNotice(turnId);
    if (openSessionId !== null) {
      waitingVoiceTurns.clear();
    } else if (nextSessionId !== null) {
      flushStagedSegmentsForSession(nextSessionId);
      for (const [key, entry] of waitingVoiceTurns.entries()) {
        if (entry.sessionId && entry.sessionId !== nextSessionId) {
          waitingVoiceTurns.delete(key);
        } else {
          entry.sessionId = nextSessionId;
        }
      }
    }
    syncWaitingVoiceIndicator();
  }
  openSessionId = nextSessionId;
  // A conversation with a name is one a reconnect can ask for by name, so the
  // wish for a blank one has been granted and stops standing in for it.
  if (openSessionId) {
    freshConversationWanted = false;
    backfillAudioTurnSessionId(openSessionId);
    backfillQueuedMessageSessionId(openSessionId);
    captureRuntime?.bind(conversationOwnershipToken, openSessionId);
    scheduleHiddenReplyRead();
    if (matchingInFlightVoiceUploads().length === 0) {
      let releasedBarrier = false;
      for (const entry of queuedMessages) {
        if (entry.waitingUploadBarrier && entry.sessionId === openSessionId) {
          entry.waitingUploadBarrier = false;
          releasedBarrier = true;
        }
      }
      if (releasedBarrier && isActiveChannel()) {
        flushQueuedMessages();
      }
    }
  }
  document.documentElement.classList.toggle("conversation-active", openSessionId !== null);
  voiceOutbox?.retryNow();
  ensureUnsentAudioTurnDraftBubbles();
  renderKeptPublications();
}

function backfillAudioTurnSessionId(sessionId) {
  for (const entry of audioTurnOutbox.values()) {
    if (
      entry.ownershipToken !== conversationOwnershipToken
      || entry.sessionId !== null
    ) continue;
    entry.sessionId = sessionId;
    const begin = entry.messages.find((message) => message.phase === "begin");
    if (begin?.session_id == null) begin.session_id = sessionId;
    if (entry.messages.at(-1)?.phase === "end") persistAudioTurn(entry.turnId);
    else void persistCapturedAudioTurnPartial(entry.turnId);
  }
  for (const draft of unsentAudioTurnDrafts.values()) {
    const record = draft.record;
    if (
      record.ownership_token !== conversationOwnershipToken
      || record.session_id != null
    ) continue;
    record.session_id = sessionId;
    if (isPersistedCompletedAudioTurnRecovery(record)) {
      const begin = record.messages.find((message) => message.phase === "begin");
      if (begin?.session_id == null) begin.session_id = sessionId;
      persistCompletedAudioTurnRecovery(record);
    } else {
      void writeAudioTurnDraft(record);
    }
  }
}

function setPeerConnection(id) {
  peerConnectionId = id || null;
}

// A conversation's persona is settled by its first turn, not by its peer: an
// empty conversation, live or not, still takes the next pick, and one holding a
// turn (or whose turns are still loading) puts the picker away and wears the
// persona its turns were spoken as.
function conversationSettled() {
  return chat.querySelector(".msg.user, .msg.assistant, .transcript-loading") !== null;
}
new MutationObserver(() => {
  document.documentElement.classList.toggle("conversation-settled", conversationSettled());
  window.Companion?.showConversationPersona?.(
    chat.querySelector(".msg[data-persona]")?.dataset.persona || null,
  );
}).observe(chat, { childList: true });

// A refused hold not yet told; a switch, a new press or a newer failure takes it back.
let pendingCaptureFailure = null;

function clearPendingTypedEchoes() {
  while (pendingTypedEchoes.length > 0) {
    clearTimeout(pendingTypedEchoes.shift().timer);
  }
}

function resetTranscript(preserveConversationOwnership = false) {
  const previousSessionId = openSessionId;
  conversationViewGeneration += 1;
  conversationInterruptedByHide = false;
  chatFollowsEnd = true;
  chatScrollTop = 0;
  pendingCaptureFailure?.abort();
  clearPendingTypedEchoes();
  if (!preserveConversationOwnership) setConversationOwnershipToken(crypto.randomUUID());
  renderedLanguage = "";
  setOpenSession(null);
  chat.replaceChildren();
  chat.classList.remove("hydrating");
  setSessionTitle("");
  // A message still waiting to be sent is not history, so nothing rebuilding
  // the transcript from the server will put it back — and the owner was never
  // told it had been dropped, because it has not been. A recording the owner has
  // not sent is the same promise in the same position.
  drawQueuedMessagesForOpenSession();
  // So is a voice message still on its way.
  for (const entry of audioTurnOutbox.values()) ensurePendingAudioTurnBubble(entry);
  if (preserveConversationOwnership && previousSessionId) {
    for (const pending of pendingDurableAudioTurns.values()) {
      if (pending.bubble && !pending.bubble.isConnected && pending.sessionId === previousSessionId) {
        chat.append(pending.bubble);
      }
    }
  }
  // And one released before its conversation was named, if it is this conversation's.
  for (const {bubble, owner} of waitingAudioTurnBubbles.values()) {
    if (owner === conversationOwnershipToken) chat.append(bubble);
  }
  ensureUnsentAudioTurnDraftBubbles();
  ensureAudioTurnAdmissionNotice();
  renderKeptPublications();
}

function setSessionTitle(title) {
  const heading = $("session-title");
  if (!heading) return;
  heading.textContent = title || "";
  heading.hidden = !title;
}

function languageDivider(language) {
  const label = languageLabel(language);
  if (!label || label === renderedLanguage) return null;
  const first = renderedLanguage === "";
  renderedLanguage = label;
  if (first) return null; // nothing changed *to* on the very first turn
  return languageDividerFor(label);
}

function languageDividerFor(label) {
  const divider = document.createElement("p");
  divider.className = "lang-divider";
  divider.setAttribute("role", "separator");
  divider.textContent = I18n.t("switchedToLanguage").replace("{language}", label);
  return divider;
}

// After a message went in out of arrival order: a divider goes where the placed order changes
// language, and nowhere else.
function rederiveLanguageDividers() {
  for (const divider of chat.querySelectorAll(".lang-divider")) divider.remove();
  let previous = "";
  for (const message of chat.querySelectorAll(".msg[data-language]")) {
    const label = message.dataset.language;
    if (previous && label !== previous) message.before(languageDividerFor(label));
    previous = label;
  }
  if (previous) renderedLanguage = previous;
}

function appendLanguageDivider(language) {
  const divider = languageDivider(language);
  if (divider) chat.appendChild(divider);
}

function openReflectionClaimInMemory(reflection) {
  if (focusModeOpen()) document.getElementById("focus-exit")?.click();
  setWorkspaceVisible(true, false);
  MemorySurface.select("memories", { focus: false });
  void loadWorkspace().then(() => {
    const sel = `#model-list [data-claim-kind="${CSS.escape(String(reflection.claim_kind || "node"))}"][data-claim-id="${CSS.escape(String(reflection.claim_id || ""))}"]`;
    const el = document.querySelector(sel);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
      el.click();
    }
  });
}

function reflectionActionHandlers(extra = {}) {
  return {
    api,
    confirmDialog: confirmSheet,
    onConfirmOpenMemory: openReflectionClaimInMemory,
    onDiscuss: async (result) => {
      setWorkspaceVisible(false);
      if (result?.session_id) {
        document.dispatchEvent(new CustomEvent("therapy:session-open", {
          detail: {
            sessionId: result.session_id,
            startVoice: true,
            autoPlayTurnId: result?.opening_turn?.has_audio ? result.opening_turn.id : null,
          },
        }));
      }
    },
    onDone: async () => {
      if (!workspace.hidden) await loadWorkspace();
    },
    ...extra,
  };
}

function attachReflectionControls(div, reflection) {
  if (!div.isConnected) {
    queueMicrotask(() => { if (div.isConnected) attachReflectionControls(div, reflection); });
    return;
  }
  const existing = div.nextElementSibling;
  if (existing?.classList.contains("chat-reflection-strip")) existing.remove();
  if (!reflection || !reflection.id) return;
  if (["confirmed", "dismissed"].includes(reflection.state)) return;
  const strip = document.createElement("div");
  strip.className = "chat-reflection-strip";
  strip.dataset.reflectionId = String(reflection.id);
  strip.appendChild(MemorySurface.renderReflectionControls(reflection, reflectionActionHandlers({
    onDone: async (action) => {
      window.Companion?.clearFocusReflection?.(reflection.id, { dismiss: true });
      if (action !== "discuss") strip.remove();
      if (!workspace.hidden) await loadWorkspace();
    },
  })));
  div.after(strip);
  if (focusModeOpen() && !chat.classList.contains("hydrating") && window.Companion?.showFocusReflection) {
    const focusControls = MemorySurface.renderReflectionControls(reflection, reflectionActionHandlers({
      onDiscussInPlace: async () => {
        window.Companion?.clearFocusReflection?.(reflection.id, { dismiss: true });
      },
      onDone: async (action) => {
        window.Companion?.clearFocusReflection?.(reflection.id, { dismiss: true });
        if (action !== "discuss") strip.remove();
        if (!workspace.hidden) await loadWorkspace();
      },
    }));
    const text = reflection.rendered_text || reflection.statement_snapshot || "";
    window.Companion.showFocusReflection({ id: reflection.id, text, controls: focusControls });
  }
}

function bindMessageTurn(div, turn) {
  if (div.classList.contains("assistant") && turn?.safety_action === true) div.dataset.safetyAction = "1";
  if (div.classList.contains("assistant") && turn?.reflection) attachReflectionControls(div, turn.reflection);
  const clientTurnId = turn?.client_turn_id || turn?.turn_id;
  if (typeof clientTurnId === "string" && clientTurnId) {
    div.dataset.clientTurnId = clientTurnId;
  }
  if (Number.isSafeInteger(turn?.presentation_seq)) div.dataset.presentationSeq = String(turn.presentation_seq);
  if (Number.isSafeInteger(turn?.covered_by_reply)) div.dataset.coveredByReply = String(turn.covered_by_reply);
  if (Number.isSafeInteger(turn?.answers_turn_id)) div.dataset.answersTurnId = String(turn.answers_turn_id);
  if (turn?.row_id != null && !div.dataset.turnId) {
    div.dataset.turnId = String(turn.row_id);
  }
  const id = turn?.id ?? turn?.answer_id;
  if (id == null || !turn.session_id) return;
  div.dataset.turnId = String(id);
  div.dataset.sessionId = String(turn.session_id);
  const generation = turn.owner_generation
    ?? (typeof activeTranscriptGeneration !== "undefined" && activeTranscriptGeneration);
  if (generation) div.dataset.ownerGeneration = generation;
  window.PresentationReceipts.watch(div);
}

function spokenTurnAudio(turn) {
  if (!turn || !turn.has_audio || turn.id == null || !turn.session_id) return null;
  return `/api/sessions/${encodeURIComponent(String(turn.session_id))}`
    + `/turns/${encodeURIComponent(String(turn.id))}/audio`;
}

function bindSpokenAudio(message, audioUrl, turn, text) {
  if (message.dataset.audioUrl !== audioUrl) {
    delete message.dataset.audioDurationMs;
    delete message.dataset.peaks;
  }
  message.dataset.audioUrl = audioUrl;
  if (Number.isSafeInteger(turn.audio_duration_ms) && turn.audio_duration_ms >= 0) {
    message.dataset.audioDurationMs = String(turn.audio_duration_ms);
  }
  if (turn.peaks) message.dataset.peaks = String(turn.peaks);
  message.dataset.transcript = text;
}

// Voice messages one reply answered together read as one message: the first keeps its
// place and plays them all, end to end. Each later one leaves a hidden marker with its
// identity, so a lookup by that identity (`messageForTurn`, `[data-client-turn-id]`)
// still finds it drawn and never draws it again.
const MERGED_VOICE_PIECES_MAX = 10;
const MERGED_VOICE_PEAK_BUCKETS = 40;
const mergedVoicePieces = new WeakMap();
const mergedVoiceMarkers = new WeakMap();

function voicePieces(message) {
  return mergedVoicePieces.get(message) || [{
    turnId: message.dataset.turnId,
    text: message.dataset.transcript || "",
    durationMs: Number(message.dataset.audioDurationMs),
    peaks: message.dataset.peaks || null,
  }];
}

function joinableVoice(message, sessionId) {
  return Boolean(message?.classList.contains("user") && message.dataset.audioUrl
    && message.dataset.sessionId === sessionId
    && voicePieces(message).every((piece) => piece.turnId
      && Number.isSafeInteger(piece.durationMs) && piece.durationMs >= 0));
}

function mergeableVoice(message, reply, sessionId) {
  return message?.dataset.coveredByReply === reply && joinableVoice(message, sessionId);
}

function adjacentMessage(node, step) {
  let next = node[step];
  while (next && !next.classList.contains("msg")) next = next[step];
  return next;
}

function mergedVoicePeaks(pieces, totalMs) {
  if (totalMs <= 0 || !pieces.some((piece) => piece.peaks)) return null;
  const decoded = pieces.map((piece) => {
    try { return piece.peaks ? [...atob(piece.peaks)].map((char) => char.charCodeAt(0)) : []; }
    catch { return []; }
  });
  const merged = new Uint8Array(MERGED_VOICE_PEAK_BUCKETS);
  for (let bucket = 0; bucket < merged.length; bucket += 1) {
    const start = bucket * totalMs / merged.length;
    const end = (bucket + 1) * totalMs / merged.length;
    let offset = 0;
    pieces.forEach((piece, index) => {
      const from = offset;
      offset += piece.durationMs;
      if (offset <= start || from >= end || piece.durationMs <= 0) return;
      const values = decoded[index];
      // A piece without stored peaks draws as VoiceWave draws a message without them.
      if (!values.length) {
        merged[bucket] = Math.max(merged[bucket], 72);
        return;
      }
      const scale = values.length / piece.durationMs;
      const first = Math.floor((Math.max(start, from) - from) * scale);
      const last = Math.min(values.length, Math.ceil((Math.min(end, offset) - from) * scale));
      for (let at = first; at < Math.max(last, first + 1); at += 1) {
        merged[bucket] = Math.max(merged[bucket], values[Math.min(at, values.length - 1)]);
      }
    });
  }
  return btoa(String.fromCharCode(...merged));
}

function coalesceVoiceTurns(message) {
  const reply = message?.dataset.coveredByReply;
  const sessionId = message?.dataset.sessionId;
  if (!reply || !mergeableVoice(message, reply, sessionId)) return;
  let head = message;
  for (let previous = adjacentMessage(head, "previousElementSibling");
    mergeableVoice(previous, reply, sessionId);
    previous = adjacentMessage(previous, "previousElementSibling")) head = previous;
  const run = [head];
  let pieces = voicePieces(head);
  for (let next = adjacentMessage(head, "nextElementSibling");
    mergeableVoice(next, reply, sessionId)
      && pieces.length + voicePieces(next).length <= MERGED_VOICE_PIECES_MAX;
    next = adjacentMessage(next, "nextElementSibling")) {
    run.push(next);
    pieces = [...pieces, ...voicePieces(next)];
  }
  if (run.length < 2) return;
  for (const piece of run.slice(1)) replaceWithMarker(piece, head);
  drawMergedVoice(head, pieces);
}

function replaceWithMarker(piece, head) {
  const marker = document.createElement("div");
  marker.className = "merged-voice-piece";
  marker.hidden = true;
  for (const key of ["clientTurnId", "turnId", "sessionId", "presentationSeq", "coveredByReply"]) {
    if (piece.dataset[key] !== undefined) marker.dataset[key] = piece.dataset[key];
  }
  mergedVoiceMarkers.set(marker, { head, piece });
  piece.replaceWith(marker);
}

function drawMergedVoice(head, pieces) {
  const { sessionId } = head.dataset;
  const text = pieces.map((piece) => piece.text.trim()).filter(Boolean).join(" ");
  const durationMs = pieces.reduce((total, piece) => total + piece.durationMs, 0);
  const peaks = mergedVoicePeaks(pieces, durationMs);
  const audioUrl = `/api/sessions/${encodeURIComponent(sessionId)}/turns/merged-audio`
    + `?ids=${pieces.map((piece) => encodeURIComponent(piece.turnId)).join(",")}`;
  mergedVoicePieces.set(head, pieces);
  head.dataset.mergedTurnIds = pieces.map((piece) => piece.turnId).join(" ");
  head.dataset.audioUrl = audioUrl;
  head.dataset.audioDurationMs = String(durationMs);
  head.dataset.transcript = text;
  if (peaks) head.dataset.peaks = peaks;
  else delete head.dataset.peaks;
  // VoiceWave.update keeps the words a player was made with.
  const words = head.querySelector(":scope > .voice-wave .voice-transcript p");
  if (words) words.textContent = text;
  else if (text) head.querySelector(":scope > .voice-wave")?.remove();
  window.Companion?.addPlayButton(head, audioUrl, { peaks, durationMs, transcript: text });
  rederiveLanguageDividers();
}

// Hands-free sends speech in parts while the owner goes on: one message, not one per part. The
// first part keeps its place and takes in each next one as its words land; until then that part
// is not drawn, and dots on the message stand for it. Speech that a drawn reply left out is a
// message of its own. Debug notices draw the parts.
const handsFreeTurns = new Set();
const HANDS_FREE_PARTS_WAIT_MS = 1000;

function replyDrawnFor(message) {
  const { clientTurnId, coveredByReply, turnId } = message.dataset;
  const reply = (clientTurnId && voiceReplyShown(clientTurnId))
    || (turnId && chat.querySelector(`.msg.assistant[data-answers-turn-id="${CSS.escape(turnId)}"]`));
  return reply ? reply.dataset.turnId || reply.dataset.liveTurnId || reply.dataset.liveExecutionId
    : coveredByReply;
}

function joinHandsFreeParts() {
  if (!handsFreeTurns.size) return;
  const debug = voiceDebugOn();
  let head = null;
  let previous = null;
  let waiting = false;
  for (let node of [...chat.children]) {
    const merged = mergedVoiceMarkers.get(node);
    if (merged) {
      if (!handsFreeTurns.has(node.dataset.clientTurnId)
          || (merged.head === previous && !waiting && replyDrawnFor(merged.head) === replyDrawnFor(node))) continue;
      // Something landed between them, or a reply to one only: that part is a message of its own again.
      drawMergedVoice(merged.head, voicePieces(merged.head)
        .filter((piece) => piece.turnId !== merged.piece.dataset.turnId));
      node.replaceWith(merged.piece);
      node = merged.piece;
    }
    if (!node.classList.contains("msg") || (!debug && node.dataset.voiceDiagnostic)) continue;
    const { sessionId } = node.dataset;
    const part = !debug && handsFreeTurns.has(node.dataset.clientTurnId)
      && (Boolean(node.dataset.voicePending) || joinableVoice(node, sessionId));
    const together = Boolean(part && head) && replyDrawnFor(head) === replyDrawnFor(node);
    const ready = together && !waiting && joinableVoice(node, sessionId) && joinableVoice(head, sessionId);
    const pieces = ready ? [...voicePieces(head), ...voicePieces(node)] : [];
    const joins = together && pieces.length <= MERGED_VOICE_PIECES_MAX;
    if (joins && ready) {
      replaceWithMarker(node, head);
      drawMergedVoice(head, pieces);
      continue;
    }
    node.toggleAttribute("data-voice-continues", joins);
    if (joins) {
      waiting = true;
      continue;
    }
    showNextVoicePart(head, waiting);
    head = part ? node : null;
    previous = node;
    waiting = false;
  }
  showNextVoicePart(head, waiting);
}

function showNextVoicePart(message, waiting) {
  if (!message) return;
  const shown = message.querySelector(":scope > [data-voice-next-part]");
  const wanted = waiting && !message.dataset.voicePending
    && !message.querySelector(":scope > .voice-processing-notice:not([data-voice-next-part])");
  if (!wanted) shown?.remove();
  else if (!shown) {
    const dots = document.createElement("div");
    dots.className = "voice-processing-notice";
    dots.dataset.voiceNextPart = "true";
    setVoiceStatus(dots, "voiceMessageTranscribing");
    message.appendChild(dots);
  }
}

// Before the next paint, whichever path drew, settled or removed a part.
new MutationObserver(joinHandsFreeParts).observe(chat, {
  childList: true, subtree: true, attributes: true,
  attributeFilter: ["data-client-turn-id", "data-voice-pending", "data-audio-url", "data-reply-to-voice"],
});

// The transcript follows its end while the owner is there: a bubble that grows
// after it lands (the waveform, the assistant chip, a language divider) or a
// dock that grows under it would otherwise leave the newest words behind the
// bar. Any scroll up that leaves the end lets go, so a reply never pulls an
// owner who went back to read.
let chatFollowsEnd = true;
let chatScrollTop = 0;

function chatAtEnd() {
  return chat.scrollHeight - chat.scrollTop - chat.clientHeight <= 32;
}

function scrollChatToEnd() {
  chatFollowsEnd = true;
  chat.scrollTop = chat.scrollHeight;
  chatScrollTop = chat.scrollTop;
}

chat.addEventListener("scroll", () => {
  // A move up that ends at the end is content shrinking under an owner still there.
  if (chat.scrollTop < chatScrollTop) {
    chatFollowsEnd = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 2;
  } else if (chat.scrollTop > chatScrollTop && chatAtEnd()) chatFollowsEnd = true;
  chatScrollTop = chat.scrollTop;
  if (!chatFollowsEnd && chat.scrollTop <= 64) void loadOlderTranscript();
}, { passive: true });

if (typeof ResizeObserver === "function") {
  const followEnd = new ResizeObserver(() => {
    if (chatFollowsEnd) scrollChatToEnd();
  });
  followEnd.observe(chat);
  new MutationObserver((mutations) => {
    for (const mutation of mutations) {
      for (const node of mutation.addedNodes) if (node instanceof Element) followEnd.observe(node);
      for (const node of mutation.removedNodes) if (node instanceof Element) followEnd.unobserve(node);
    }
  }).observe(chat, { childList: true });
}

function findLiveSpeakingBubble(turn) {
  if (!turn || turn.role !== "assistant") return null;
  const sessionId = typeof turn.session_id === "string" && turn.session_id ? turn.session_id : null;
  const turnId = Number.isSafeInteger(turn.id) ? String(turn.id) : null;
  const streamId = typeof turn.stream_id === "string" && turn.stream_id ? turn.stream_id : null;
  const pseq = Number.isSafeInteger(turn.presentation_seq) ? String(turn.presentation_seq) : null;
  for (const el of chat.querySelectorAll('.msg.assistant[data-live-speaking="true"]')) {
    if (sessionId && el.dataset.liveSessionId && el.dataset.liveSessionId !== sessionId) continue;
    if (turnId && el.dataset.liveTurnId === turnId) return el;
    if (streamId && el.dataset.streamId === streamId) return el;
    if (pseq && el.dataset.presentationSeq === pseq) return el;
  }
  return null;
}

const pendingLiveSpeaking = new Map();

function matchesPendingLiveSpeaking(entry, { executionId = null, streamId = null, turnId = null, sessionId = null } = {}) {
  if (!entry) return false;
  if (sessionId && entry.session_id && entry.session_id !== sessionId) return false;
  if (executionId && entry.execution_id === executionId) return true;
  if (streamId && entry.stream_id === streamId) return true;
  const entryTurnId = Number.isSafeInteger(entry.id) ? String(entry.id) : null;
  if (turnId && entryTurnId === turnId) return true;
  return false;
}

function dropPendingLiveSpeaking(criteria) {
  for (const [key, entry] of pendingLiveSpeaking.entries()) {
    if (matchesPendingLiveSpeaking(entry, criteria)) pendingLiveSpeaking.delete(key);
  }
}

function takePendingLiveSpeaking(criteria) {
  for (const [key, entry] of pendingLiveSpeaking.entries()) {
    if (matchesPendingLiveSpeaking(entry, criteria)) {
      pendingLiveSpeaking.delete(key);
      return entry;
    }
  }
  return null;
}

function renderLiveSpeakingBubble(msg, { announced }) {
  const executionId = typeof msg.execution_id === "string" && msg.execution_id ? msg.execution_id : null;
  if (!executionId) return null;
  const sessionId = typeof msg.session_id === "string" && msg.session_id ? msg.session_id : null;
  const streamId = typeof msg.stream_id === "string" && msg.stream_id ? msg.stream_id : null;
  const turnId = Number.isSafeInteger(msg.id) ? String(msg.id) : null;
  appendLanguageDivider(msg.language);
  const div = document.createElement("div");
  div.className = "msg assistant";
  div.dataset.liveSpeaking = "true";
  div.dataset.liveExecutionId = executionId;
  if (sessionId) div.dataset.liveSessionId = sessionId;
  if (turnId) div.dataset.liveTurnId = turnId;
  if (streamId) div.dataset.streamId = streamId;
  if (Number.isSafeInteger(msg.presentation_seq)) {
    div.dataset.presentationSeq = String(msg.presentation_seq);
  }
  const label = languageLabel(msg.language);
  if (label) div.dataset.language = label;
  chat.appendChild(div);
  positionByPresentationSeq(div, msg.presentation_seq);
  window.Companion?.attachLiveSpeaking?.(div, { announced });
  markVoiceReplyShown(div, msg.reply_to_voice_turn_ids);
  if (chatFollowsEnd) scrollChatToEnd();
  return div;
}

function clearTransientLiveSpeaking() {
  pendingLiveSpeaking.clear();
  const bubbles = [...chat.querySelectorAll('.msg.assistant[data-live-speaking="true"]')];
  if (!bubbles.length) return;
  for (const bubble of bubbles) {
    window.Companion?.cancelLiveSpeaking?.(bubble);
    bubble.remove();
  }
  rederiveLanguageDividers();
}

function positionByPresentationSeq(div, seq) {
  if (!Number.isSafeInteger(seq)) return false;
  let later = null;
  for (let node = div.previousElementSibling; node; node = node.previousElementSibling) {
    if (node.dataset.presentationSeq === undefined) continue;
    if (Number(node.dataset.presentationSeq) <= seq) break;
    later = node;
  }
  if (!later) return false;
  later.before(div);
  rederiveLanguageDividers();
  return true;
}

function handleReplySpeaking(msg) {
  if ((msg.pc_id && msg.pc_id !== peerConnectionId) || !acceptsTranscriptEvent(msg)) return;
  const executionId = typeof msg.execution_id === "string" && msg.execution_id ? msg.execution_id : null;
  if (!executionId) return;
  const sessionId = typeof msg.session_id === "string" && msg.session_id ? msg.session_id : null;
  const streamId = typeof msg.stream_id === "string" && msg.stream_id ? msg.stream_id : null;
  const turnId = Number.isSafeInteger(msg.id) ? String(msg.id) : null;

  if (msg.phase === "end") {
    if (typeof dropActiveLivePlayout === "function") {
      dropActiveLivePlayout({ executionId, streamId, turnId, discarded: msg.discarded === true });
    }
    if (msg.discarded !== true) return;
    dropPendingLiveSpeaking({ executionId, streamId, turnId, sessionId });
    let removed = false;
    for (const el of [...chat.querySelectorAll('.msg.assistant[data-live-speaking="true"]')]) {
      if (sessionId && el.dataset.liveSessionId && el.dataset.liveSessionId !== sessionId) continue;
      if (
        el.dataset.liveExecutionId === executionId
        || (streamId && el.dataset.streamId === streamId)
        || (turnId && el.dataset.liveTurnId === turnId)
      ) {
        window.Companion?.cancelLiveSpeaking?.(el);
        el.remove();
        removed = true;
      }
    }
    if (removed) rederiveLanguageDividers();
    return;
  }
  if (msg.phase === "sounding") {
    noteLiveSpeakingSounding(msg);
    const bubble = (turnId && sessionId && messageForTurn(sessionId, msg.id))
      || [...chat.querySelectorAll(".msg.assistant")].find((el) => (
        el.dataset.liveExecutionId === executionId
        || (streamId && el.dataset.streamId === streamId)
        || (turnId && el.dataset.liveTurnId === turnId)
      ));
    if (bubble) {
      dropPendingLiveSpeaking({ executionId, streamId, turnId, sessionId });
      window.Companion?.attachLiveSpeaking?.(bubble);
      return;
    }
    const queued = takePendingLiveSpeaking({ executionId, streamId, turnId, sessionId });
    if (queued) renderLiveSpeakingBubble(queued, { announced: false });
    return;
  }
  if (msg.phase !== "start") return;

  if (turnId && sessionId) {
    const existingCanonical = messageForTurn(sessionId, msg.id);
    if (existingCanonical) {
      dropPendingLiveSpeaking({ executionId, streamId, turnId, sessionId });
      markVoiceReplyShown(existingCanonical, msg.reply_to_voice_turn_ids);
      return;
    }
  }
  for (const el of chat.querySelectorAll('.msg.assistant[data-live-speaking="true"]')) {
    if (
      el.dataset.liveExecutionId === executionId
      || (streamId && el.dataset.streamId === streamId)
      || (turnId && el.dataset.liveTurnId === turnId)
    ) {
      markVoiceReplyShown(el, msg.reply_to_voice_turn_ids);
      return;
    }
  }
  // A reply whose audio is queued behind one currently being heard waits until
  // `sounding` or its canonical transcript arrives instead of drawing an
  // unplayable flat placeholder beneath the active reply.
  if (window.Companion?.hasActiveLiveSpeaking?.()) {
    pendingLiveSpeaking.set(executionId, msg);
    return;
  }
  clearTransientLiveSpeaking();
  renderLiveSpeakingBubble(msg, { announced: true });
}

if (typeof Transport !== "undefined" && typeof Transport.subscribe === "function") {
  Transport.subscribe((next) => {
    if (next === "offline" || next === "failed") clearTransientLiveSpeaking();
  });
}

function upgradePersistedMessage(role, text, turn) {
  const audioUrl = spokenTurnAudio(turn);
  if (role !== "assistant" && (role !== "user" || !audioUrl)) return false;
  if (!turn || turn.id == null || !turn.session_id) return false;
  const turnId = String(turn.id);
  const sessionId = String(turn.session_id);
  let existing = messageForTurn(sessionId, turnId);
  if (!existing && role === "assistant") existing = findLiveSpeakingBubble(turn);
  if (!existing?.classList.contains(role)) return false;
  if (existing.dataset.mergedTurnIds) return true;
  const upgradingLive = existing.dataset.liveSpeaking === "true";
  if (upgradingLive) {
    delete existing.dataset.liveSpeaking;
    delete existing.dataset.liveExecutionId;
    delete existing.dataset.liveTurnId;
    delete existing.dataset.liveSessionId;
    const label = languageLabel(turn.language);
    if (label && existing.dataset.language !== label) {
      existing.dataset.language = label;
      rederiveLanguageDividers();
    }
    bindMessageTurn(existing, turn);
    positionByPresentationSeq(existing, turn.presentation_seq);
  }
  if (role === "assistant") {
    dropPendingLiveSpeaking({
      streamId: typeof turn.stream_id === "string" && turn.stream_id ? turn.stream_id : null,
      turnId,
      sessionId,
    });
    if (turn.safety_action === true) existing.dataset.safetyAction = "1";
    markVoiceReplyShown(existing, turn.reply_to_voice_turn_ids);
  }

  if (!audioUrl) {
    const wave = existing.querySelector(":scope > .voice-wave");
    if (upgradingLive || (wave && !existing.dataset.audioUrl)) {
      if (turn.audio_pending === true && wave) {
        existing.dataset.transcript = text;
        window.VoiceWave?.update?.(wave, { transcript: text }, false, { preserveProgress: true });
      } else {
        window.Companion?.cancelLiveSpeaking?.(existing);
        wave?.remove();
        for (const node of [...existing.childNodes]) {
          if (node.nodeType === Node.TEXT_NODE) node.remove();
        }
        existing.appendChild(document.createTextNode(text));
        appendReplyRetry(existing, role, turn);
      }
      if (chatFollowsEnd) scrollChatToEnd();
    }
    return true;
  }
  bindSpokenAudio(existing, audioUrl, turn, text);
  for (const node of [...existing.childNodes]) {
    if (node.nodeType === Node.TEXT_NODE) node.remove();
  }
  window.Companion?.addPlayButton(existing, audioUrl, {
    peaks: existing.dataset.peaks || null,
    durationMs: Number(existing.dataset.audioDurationMs),
    transcript: text,
  });
  if (chatFollowsEnd) scrollChatToEnd();
  return true;
}

function addMessage(role, text, language, turn = null, persona = null, { scroll = false } = {}) {
  appendLanguageDivider(language);
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  if (role === "user" && turn?.modality === "text") {
    div.dataset.typedTurn = "true";
    div.dataset.echoReceived = "true";
  }
  const label = languageLabel(language);
  if (label) div.dataset.language = label;
  // The persona the conversation was opened under, frozen onto the turn so a
  // later pick cannot repaint it. Absent on a live turn, which is by definition
  // the current persona and follows it.
  if (persona) div.dataset.persona = persona;
  bindMessageTurn(div, turn);
  // A voice turn carries its audio and waveform data; companion.js's observer
  // reads these to attach the shared player (it owns playback for every
  // surface, so this must not grow a second one).
  const audioUrl = spokenTurnAudio(turn);
  if (audioUrl) bindSpokenAudio(div, audioUrl, turn, text);
  // A spoken turn *is* the waveform; its words live in the collapsed
  // transcript the player builds, so printing them here too would say
  // everything twice.
  if (!audioUrl) div.appendChild(document.createTextNode(text));
  appendReplyRetry(div, role, turn);
  chat.appendChild(div);
  if (Number.isSafeInteger(turn?.presentation_seq)) {
    let later = null;
    for (let node = div.previousElementSibling; node; node = node.previousElementSibling) {
      if (node.dataset.presentationSeq === undefined) continue;
      if (Number(node.dataset.presentationSeq) <= turn.presentation_seq) break;
      later = node;
    }
    if (later) {
      later.before(div);
      rederiveLanguageDividers();
    }
  }
  if (role === "assistant") {
    dropPendingLiveSpeaking({
      streamId: typeof turn?.stream_id === "string" && turn.stream_id ? turn.stream_id : null,
      turnId: turn?.id != null ? String(turn.id) : null,
      sessionId: typeof turn?.session_id === "string" && turn.session_id ? turn.session_id : null,
    });
    markVoiceReplyShown(div, turn?.reply_to_voice_turn_ids);
  }
  else if (role === "user" && div.dataset.clientTurnId) {
    drawDurableVoiceNotice(div.dataset.clientTurnId, div);
    // Words that arrive after the reply answering them with others.
    const reply = voiceReplyShown(div.dataset.clientTurnId);
    const replyKey = reply?.dataset.turnId || reply?.dataset.liveTurnId;
    if (!div.dataset.coveredByReply && replyKey
        && reply.dataset.replyToVoice.split(" ").length > 1) {
      div.dataset.coveredByReply = replyKey;
    }
  }
  if (role === "user") coalesceVoiceTurns(div);
  // Only explicit owner submissions (scroll: true) pull a scrolled-up reader
  // back to the end; server turns and page-drawn error notices follow only when
  // already at the end.
  if (scroll || chatFollowsEnd) scrollChatToEnd();
  return div;
}

// A batch lands at the end, once, after the frame that laid it out. Scrolling
// per message is right for a live turn and wrong for a rendered transcript:
// the heading and the leaving skeleton both change the transcript's own
// height, so the last of sixty clamps against a box that is about to shrink
// and stops short of the conversation the owner came back for.
function scrollTranscriptToLatest() {
  requestAnimationFrame(scrollChatToEnd);
}

// Where an owner who left the end is reading: the first stored message still in
// view, and how far below the transcript's top it sits.
function readingPlace() {
  if (chatFollowsEnd) return null;
  const top = chat.getBoundingClientRect().top;
  const message = [...chat.querySelectorAll(".msg[data-turn-id]")]
    .find((candidate) => candidate.getBoundingClientRect().bottom > top);
  return {
    sessionId: message?.dataset.sessionId,
    turnId: message?.dataset.turnId,
    offset: message ? message.getBoundingClientRect().top - top : 0,
    scrollTop: chat.scrollTop,
  };
}

// A transcript drawn again puts that message back where it was, now and after the
// frame that lays out what was drawn; with no place, it goes to the end.
function returnToReadingPlace(place) {
  if (!place) {
    scrollTranscriptToLatest();
    return;
  }
  const restore = () => {
    const message = place.turnId === undefined ? null : chat.querySelector(
      `.msg[data-session-id="${CSS.escape(place.sessionId)}"][data-turn-id="${CSS.escape(place.turnId)}"]`,
    );
    chat.scrollTop = message
      ? chat.scrollTop + message.getBoundingClientRect().top - chat.getBoundingClientRect().top - place.offset
      : place.scrollTop;
    chatFollowsEnd = false;
    chatScrollTop = chat.scrollTop;
  };
  restore();
  requestAnimationFrame(() => { if (!chatFollowsEnd) restore(); });
}

function placeSettledTranscript(added, sentAt, presentationSeq) {
  if (!added?.isConnected) return;
  const msgPseq = Number.isSafeInteger(presentationSeq) ? presentationSeq : null;
  if (msgPseq === null) {
    if (sentAt?.isConnected) {
      sentAt.replaceWith(added);
      rederiveLanguageDividers();
    }
    return;
  }
  const nodes = [...chat.childNodes];
  const sentAtIdx = sentAt?.isConnected ? nodes.indexOf(sentAt) : -1;
  let lastLeIdx = -1;
  let lastLeNode = null;
  let firstGtIdx = -1;
  let firstGtNode = null;
  for (let i = 0; i < nodes.length; i += 1) {
    const node = nodes[i];
    if (node === added || node.nodeType !== Node.ELEMENT_NODE) continue;
    if (node.dataset?.presentationSeq === undefined) continue;
    const seq = Number(node.dataset.presentationSeq);
    if (seq <= msgPseq) {
      lastLeIdx = i;
      lastLeNode = node;
    } else if (firstGtIdx === -1) {
      firstGtIdx = i;
      firstGtNode = node;
    }
  }
  if (sentAtIdx >= 0) {
    const afterLower = lastLeIdx < sentAtIdx;
    const beforeUpper = firstGtIdx === -1 || sentAtIdx < firstGtIdx;
    if (afterLower && beforeUpper) {
      sentAt.replaceWith(added);
    } else if (lastLeNode && sentAtIdx < lastLeIdx) {
      lastLeNode.after(added);
    } else if (firstGtNode && sentAtIdx > firstGtIdx) {
      firstGtNode.before(added);
    } else if (firstGtNode) {
      firstGtNode.before(added);
    } else if (lastLeNode) {
      lastLeNode.after(added);
    }
    rederiveLanguageDividers();
  } else if (firstGtNode) {
    firstGtNode.before(added);
    rederiveLanguageDividers();
  }
}

function reconcileTypedEcho(
  text,
  language,
  turnId = null,
  sessionId = null,
  sourceChannel = null,
  presentationSeq = null,
  clientTurnId = null,
) {
  for (let i = pendingTypedEchoes.length - 1; i >= 0; i -= 1) {
    const p = pendingTypedEchoes[i];
    const staleElement = !p.element?.isConnected;
    const wrongOwner = p.ownershipToken && p.ownershipToken !== conversationOwnershipToken;
    const wrongChannel = sourceChannel && p.channel && p.channel !== sourceChannel;
    const wrongSession = sessionId && p.sessionId && p.sessionId !== sessionId;
    if (staleElement || wrongOwner || wrongChannel || wrongSession) {
      clearTimeout(p.timer);
      pendingTypedEchoes.splice(i, 1);
    }
  }
  const hasClientKey = typeof clientTurnId === "string" && clientTurnId.length > 0;
  let index = -1;
  if (hasClientKey) {
    index = pendingTypedEchoes.findIndex((pending) => pending.clientTurnId === clientTurnId);
  } else {
    index = pendingTypedEchoes.findIndex((pending) => pending.text === text);
  }
  const effectiveSessionId = sessionId || openSessionId || null;
  const alreadyDrawn = turnId != null && effectiveSessionId
    ? messageForTurn(effectiveSessionId, turnId) : null;
  let element = null;
  if (index >= 0) {
    const [matched] = pendingTypedEchoes.splice(index, 1);
    clearTimeout(matched.timer);
    element = matched.element;
  } else if (hasClientKey) {
    // Reconcile against an unacknowledged DOM bubble carrying this submission key
    // even if it was evicted from the bounded pendingTypedEchoes timer queue.
    element = [...chat.querySelectorAll(".msg.user[data-typed-turn]")].find(
      (el) =>
        (el.dataset.rtcSubmissionId === clientTurnId ||
          el.dataset.clientTurnId === clientTurnId) &&
        (!effectiveSessionId || !el.dataset.sessionId || el.dataset.sessionId === effectiveSessionId),
    ) || null;
  }
  if (!element) {
    if (!alreadyDrawn) return false;
    if (hasClientKey && !alreadyDrawn.dataset.clientTurnId) {
      alreadyDrawn.dataset.clientTurnId = clientTurnId;
    }
    if (Number.isSafeInteger(presentationSeq) && alreadyDrawn.dataset.presentationSeq === undefined) {
      alreadyDrawn.dataset.presentationSeq = String(presentationSeq);
    }
    const label = languageLabel(language);
    if (label && !alreadyDrawn.dataset.language) {
      alreadyDrawn.dataset.language = label;
    }
    rederiveLanguageDividers();
    if (waitingVoiceTurns.size > 0) syncWaitingVoiceIndicator();
    return true;
  }
  if (alreadyDrawn && alreadyDrawn !== element) {
    // History/status/delta recovery already rendered this canonical turn before
    // the separate RTC echo arrived: retire the superseded optimistic bubble.
    element.remove();
    if (hasClientKey && !alreadyDrawn.dataset.clientTurnId) {
      alreadyDrawn.dataset.clientTurnId = clientTurnId;
    }
    if (Number.isSafeInteger(presentationSeq) && alreadyDrawn.dataset.presentationSeq === undefined) {
      alreadyDrawn.dataset.presentationSeq = String(presentationSeq);
    }
    const label = languageLabel(language);
    if (label && !alreadyDrawn.dataset.language) {
      alreadyDrawn.dataset.language = label;
    }
    rederiveLanguageDividers();
    if (waitingVoiceTurns.size > 0) syncWaitingVoiceIndicator();
    return true;
  }
  element.removeAttribute("data-awaiting-echo");
  element.removeAttribute("data-echo-timed-out");
  element.dataset.echoReceived = "true";
  if (turnId != null && !element.dataset.turnId) {
    element.dataset.turnId = String(turnId);
  }
  if (effectiveSessionId && !element.dataset.sessionId) {
    element.dataset.sessionId = String(effectiveSessionId);
  }
  if (typeof clientTurnId === "string" && clientTurnId && !element.dataset.clientTurnId) {
    element.dataset.clientTurnId = clientTurnId;
  }
  if (Number.isSafeInteger(presentationSeq) && element.dataset.presentationSeq === undefined) {
    element.dataset.presentationSeq = String(presentationSeq);
  }
  // Bind the echoed language onto the bubble so subsequent out-of-order
  // inserts rebuild language dividers identically to a reopened session.
  const label = languageLabel(language);
  if (label) {
    element.dataset.language = label;
    rederiveLanguageDividers();
  }
  if (waitingVoiceTurns.size > 0) syncWaitingVoiceIndicator();
  return true;
}


// Render the resumed transcript once per connection. The offer answer carries
// it (rendered synchronously on connect, below); the data-channel `session`
// replay is a deduped fallback. `historyLoaded` guards against the fallback
// re-rendering, and rendering before any live turn keeps ordering correct.
function renderHistoryOnce(
  sessionId, turns, resumed, persona = null, voiceIntakes = [],
) {
  if (sessionId && sessionId === openSessionId) {
    for (const turn of turns) {
      upgradePersistedMessage(turn.role, turn.text, turn);
    }
  }
  if (historyLoaded) {
    // The transcript is settled, but the *name* may only be arriving now. A
    // conversation nobody has spoken into yet is not stored, so the offer
    // answers a new one with no id at all and the channel's own greeting is
    // the first thing that can say which conversation this is. Without taking
    // it, every reconnect falls back to the last conversation instead — the
    // owner asks for a blank one, the connection blips, and they are put back
    // in yesterday's without being told.
    if (sessionId && !openSessionId) setOpenSession(sessionId);
    reconcileCanonicalVoiceTurns(turns);
    reconcileDurableVoiceIntakeHistory(voiceIntakes);
    return;
  }
  historyLoaded = true;
  clearTranscriptSkeleton();
  if (!sessionId || sessionId !== openSessionId) {
    setOpenSession(sessionId);
    for (const turn of turns) {
      addMessage(turn.role, turn.text, turn.language, turn, persona);
    }
    drawQueuedMessagesForOpenSession();
    renderKeptPublications();
    scrollTranscriptToLatest();
  } else {
    const awaitingEchoes = [
      ...chat.querySelectorAll(".msg[data-awaiting-echo], .msg[data-echo-timed-out]"),
    ];
    const settledCount = chat.querySelectorAll(
      ".msg:not([data-voice-pending]):not([data-awaiting-echo]):not([data-echo-timed-out]):not([data-queued])"
      + ":not([data-voice-unheard]):not([data-voice-unsent])"
      + ":not([data-voice-storage-full]):not([data-voice-recovery-unavailable])"
      + ":not([data-voice-kept-publication]):not([data-voice-still-finishing])"
      + ":not([data-voice-capture-failed]):not([data-live-speaking])",
    ).length + chat.querySelectorAll(".merged-voice-piece").length;
    // Live relay can put my screen ahead of storage. Only a server lead proves
    // I am missing words; equal or shorter history leaves what I can see alone.
    // Whether a rebuild ran, and the two numbers that decided it. A transcript
    // that came back missing a turn cannot otherwise say whether the server
    // never offered it or the guard declined to draw it.
    console.info(
      `[history] state ${sessionId || "none"} turns=${turns.length}`
      + ` settled=${settledCount} rebuild=${turns.length > settledCount}`,
    );
    if (turns.length > settledCount) {
      const place = readingPlace();
      const priorLegacyTextCounts = new Map();
      for (const el of chat.querySelectorAll(
        ".msg.user[data-typed-turn]:not([data-awaiting-echo]):not([data-echo-timed-out]):not([data-queued])",
      )) {
        if (el.dataset.clientTurnId) continue;
        const t = el.textContent || "";
        priorLegacyTextCounts.set(t, (priorLegacyTextCounts.get(t) || 0) + 1);
      }
      for (const element of awaitingEchoes) element.remove();
      renderedLanguage = "";
      clearTransientLiveSpeaking();
      chat.replaceChildren();
      for (const turn of turns) {
        addMessage(turn.role, turn.text, turn.language, turn, persona);
      }
      const landedClientIds = new Set();
      const newLegacyTextCounts = new Map();
      for (const turn of turns) {
        if (turn.role === "user" && turn.modality === "text") {
          if (typeof turn.client_turn_id === "string" && turn.client_turn_id) {
            landedClientIds.add(turn.client_turn_id);
          } else {
            const t = turn.text || "";
            newLegacyTextCounts.set(t, (newLegacyTextCounts.get(t) || 0) + 1);
          }
        }
      }
      const newlyLandedByText = new Map();
      for (const [t, count] of newLegacyTextCounts.entries()) {
        const delta = count - (priorLegacyTextCounts.get(t) || 0);
        if (delta > 0) newlyLandedByText.set(t, delta);
      }
      for (const element of awaitingEchoes) {
        const subId = element.dataset.rtcSubmissionId || "";
        let matched = false;
        if (subId && landedClientIds.has(subId)) {
          matched = true;
        } else {
          const t = element.textContent || "";
          const remaining = newlyLandedByText.get(t) || 0;
          if (remaining > 0) {
            newlyLandedByText.set(t, remaining - 1);
            matched = true;
          }
        }
        if (matched) {
          const pIdx = pendingTypedEchoes.findIndex((p) => p.element === element);
          if (pIdx >= 0) {
            clearTimeout(pendingTypedEchoes[pIdx].timer);
            pendingTypedEchoes.splice(pIdx, 1);
          }
        } else {
          chat.appendChild(element);
        }
      }
      drawQueuedMessagesForOpenSession();
      for (const entry of audioTurnOutbox.values()) {
        ensurePendingAudioTurnBubble(entry);
      }
      const renderedVoiceTurnIds = new Set(
        turns
          .map((turn) => (typeof turn.client_turn_id === "string" ? turn.client_turn_id : null))
          .filter(Boolean),
      );
      for (const [turnId, pending] of pendingDurableAudioTurns.entries()) {
        if (
          pending.bubble
          && !pending.bubble.isConnected
          && !renderedVoiceTurnIds.has(turnId)
          && (!pending.sessionId || pending.sessionId === openSessionId)
        ) {
          chat.append(pending.bubble);
        }
      }
      for (const [turnId, waiting] of waitingAudioTurnBubbles.entries()) {
        if (
          waiting.bubble
          && !waiting.bubble.isConnected
          && !renderedVoiceTurnIds.has(turnId)
          && waiting.owner === conversationOwnershipToken
          && (waiting.sessionId == null || waiting.sessionId === openSessionId)
        ) {
          chat.append(waiting.bubble);
        }
      }
      ensureUnsentAudioTurnDraftBubbles();
      ensureAudioTurnAdmissionNotice();
      renderKeptPublications();
      returnToReadingPlace(place);
    } else if (turns.length) {
      const unresolved = [...chat.querySelectorAll(".msg.user[data-typed-turn]:not([data-turn-id])")];
      if (unresolved.length) {
        const knownIds = new Set(
          [...chat.querySelectorAll(".msg[data-turn-id]")].map((el) => el.dataset.turnId),
        );
        const keyedCandidates = turns.filter(
          (turn) => turn.role === "user" && turn.modality === "text"
            && typeof turn.client_turn_id === "string" && turn.client_turn_id
            && turn.id != null && !knownIds.has(String(turn.id)),
        );
        const candidates = turns.filter(
          (turn) => isIdentityFreeTypedRow(turn)
            && turn.id != null && !knownIds.has(String(turn.id)),
        );
        for (const el of unresolved) {
          const subId = el.dataset.rtcSubmissionId || "";
          let matched = null;
          if (subId) {
            const kIdx = keyedCandidates.findIndex((turn) => turn.client_turn_id === subId);
            if (kIdx >= 0) [matched] = keyedCandidates.splice(kIdx, 1);
          }
          if (!matched) {
            const idx = candidates.findIndex((turn) => (turn.text || "") === (el.textContent || ""));
            if (idx >= 0) [matched] = candidates.splice(idx, 1);
          }
          if (!matched) continue;
          bindMessageTurn(el, matched);
          el.removeAttribute("data-awaiting-echo");
          el.removeAttribute("data-echo-timed-out");
          el.dataset.echoReceived = "true";
          const label = languageLabel(matched.language);
          if (label && !el.dataset.language) el.dataset.language = label;
          const pIdx = pendingTypedEchoes.findIndex((p) => p.element === el);
          if (pIdx >= 0) {
            clearTimeout(pendingTypedEchoes[pIdx].timer);
            pendingTypedEchoes.splice(pIdx, 1);
          }
        }
        rederiveLanguageDividers();
      }
    }
  }
  reconcileDurableVoiceIntakeHistory(voiceIntakes);
  // Listening is a promise about the channel: an offer answer renders this before
  // the new peer can carry anything, and `advertiseControlReady` says so then.
  if (resumed && isActiveChannel()) setStatus("resumed", "listening");
}

// The permission an Open from a kept recording's card gives its own read, so that
// one navigation, and nothing after it, connects to deliver what was published.
let keptOpen = null;

function isDeletedConversationError(error) {
  return error?.status === 404 && error.message === "Session deleted";
}

// The outbox learns a conversation's fate from the server's answer to its delivery.
function noteKeptConversation() {
  voiceOutbox?.pump();
}

function holdsKeptWork(session) {
  return [...audioTurnOutbox.values()].some((entry) => entry.ledger && entry.sessionId === session)
    || [...unsentAudioTurnDrafts.values()].some(({record}) => record.nativePublication && record.session_id === session)
    || Boolean(captureRecoveryStore?.items().some(({record}) => (record.session ?? record.intent?.session) === session));
}

function landInKeptConversation(session, permit = null) {
  for (const entry of audioTurnOutbox.values()) ensurePendingAudioTurnBubble(entry);
  if (!permit || keptOpen !== permit || permit.session !== session) return;
  keptOpen = null;
  connectUnlessChannelIsOpening();
}

// On reload the dispatcher restores its queue before the page knows which channel will replay it.
let awaitingVoiceReconnect = true;

function releaseVoiceReconnectWait() {
  if (!awaitingVoiceReconnect) return;
  awaitingVoiceReconnect = false;
  voiceOutbox.pump();
}

function needsVoiceUpload(entry) {
  if (!entry.ledger || !entry.sessionId) return false;
  if (openSessionId && entry.sessionId !== openSessionId) return true;
  if (isActiveChannel() || awaitingVoiceReconnect) return false;
  return !openSessionId || entry.undelivered || entry.postOwed === true;
}

function waitingForVoiceReplay(id) {
  const entry = audioTurnOutbox.get(id);
  return entry?.ledger && !needsVoiceUpload(entry);
}

async function keptPublications() {
  // The store can announce drafts before the runtime has restored earlier publications.
  if (!captureRuntime.hydrated) await captureRuntime.ready;
  if (!captureRecoveryStore || !([...audioTurnOutbox.values()].some(needsVoiceUpload)
    || [...unsentAudioTurnDrafts.values()].some(({record}) => record.nativePublication))) return [];
  const rows = await captureRecoveryStore.publications() ?? [];
  return rows.filter(row => {
    if ((!row.pcm?.length && !(row.segmentCount > 0)) || !row.session) return false;
    const entry = audioTurnOutbox.get(row.id);
    const draft = unsentAudioTurnDrafts.get(row.id)?.record;
    return (entry?.sessionId === row.session && needsVoiceUpload(entry))
      || (draft?.nativePublication && draft.session_id === row.session);
  }).map((row) => ({
    ...row, settle: (outcome) => settleKeptPublication(row, outcome),
  }));
}

async function settleKeptPublication(row, outcome) {
  const {id, session} = row;
  if (outcome === "accepted") {
    await captureRuntime.delivered(row);
    if (audioTurnOutbox.has(id)) settleDurablyAcceptedAudioTurn(id, session);
  } else if (audioTurnOutbox.get(id)?.ledger) {
    settleUndeliveredAudioTurn(id);
    await captureRecoveryStore.failPublication(id, session, true);
    await discardUndeliveredAudioTurn(id);
  }
  if (!unsentAudioTurnDrafts.get(id)?.record.nativePublication) return;
  if (outcome === "accepted") forgetUnsentAudioTurnDraft(id);
  else {
    await captureRecoveryStore.failPublication(id, session, true);
    await discardUnsentAudioTurnDraft(id);
  }
}

function renderKeptPublications() {
  voiceOutbox?.pump();
}

// The read of the conversation being opened, made again by the page itself while no server
// answers it. Its skeleton stands meanwhile, and once told the retry row does.
let transcriptPatience = null;

function keepReadingConversation(sessionId, sequence, error, again) {
  if (!Reconnect.mayPass(error)) return false;
  if (transcriptPatience?.sessionId !== sessionId) {
    transcriptPatience?.tries.stop();
    transcriptPatience = { sessionId, tries: Reconnect.patience() };
  }
  const told = transcriptPatience.tries.failed(() => {
    if (sequence === conversationReadSequence && !peerConnectionId) again();
  });
  if (told) {
    showTranscriptRetry(() => {
      transcriptPatience = null;
      void readConversation(sessionId);
    });
  }
  return true;
}

function transcriptWasRead() {
  transcriptPatience?.tries.stop();
  transcriptPatience = null;
  chat.querySelector(".transcript-retry")?.remove();
}

// Opening a conversation is reading it. No peer, no microphone, no presence
// change — connecting is what saying something does, and only then.
async function readConversation(sessionId, { keptPermit = null, landing = null, again = false, focusTurnId = null, startVoice = false, autoPlayTurnId = null } = {}) {
  if (typeof sessionId !== "string" || !sessionId) return;
  const sequence = ++conversationReadSequence;
  const sameSession = sessionId === openSessionId;
  const place = sameSession ? readingPlace() : null;
  if (!again) {
    resetTranscript(sameSession);
    if (sameSession) setOpenSession(sessionId);
    for (const pending of pendingDurableAudioTurns.values()) {
      if (pending.bubble && !pending.bubble.isConnected && pending.sessionId === sessionId) {
        chat.append(pending.bubble);
      }
    }
    showTranscriptSkeleton();
  }
  try {
    const detail = landing ?? await readSessionTail(sessionId, place);
    // Only this device's store says which unanswered recordings are parts of one hands-free message.
    if (audioTurnOutboxHydrationState === "pending"
      && (detail.voice_intakes || []).filter((intake) => intake?.status === "processing").length > 1) {
      await Promise.race([
        audioTurnOutboxHydration, new Promise((resolve) => { setTimeout(resolve, HANDS_FREE_PARTS_WAIT_MS); }),
      ]);
    }
    // Superseded by a later read, or by a connection that now owns the
    // transcript: either way this answer is about a conversation that is no
    // longer the one on screen.
    if (sequence !== conversationReadSequence || peerConnectionId) {
      const cause = sequence !== conversationReadSequence
        ? (peerConnectionId ? "sequence+peer" : "sequence")
        : "peer";
      console.info(
        `[history] read ${sessionId} superseded before it was drawn (${cause})`,
      );
      return;
    }
    console.info(`[history] read ${sessionId} turns=${(detail.turns || []).length}`);
    transcriptWasRead();
    clearTranscriptSkeleton();
    setOpenSession(sessionId);
    setSessionTitle(detail.session?.title || "");
    const persona = detail.session?.persona || null;
    rememberReadTranscript(sessionId, detail);
    startHistoryPaging(sessionId, detail);
    // What still waits was drawn first and is newer than what is read.
    const waiting = [...chat.querySelectorAll(":scope > .msg")];
    const arrived = waiting.filter((row) => row.dataset.turnId);
    const detailIds = new Set();
    const moveRowWithAttachments = (row, useSeq = false) => {
      const attached = [];
      let sibling = row.nextElementSibling;
      while (sibling && (sibling.classList.contains("chat-reflection-strip") || sibling.classList.contains("care-safety-strip"))) {
        attached.push(sibling);
        sibling = sibling.nextElementSibling;
      }
      chat.append(row);
      if (useSeq && row.dataset.presentationSeq !== undefined) {
        positionByPresentationSeq(row, Number(row.dataset.presentationSeq));
      }
      if (attached.length) row.after(...attached);
    };
    for (const turn of detail.turns || []) {
      const turnSession = turn?.session_id ?? sessionId;
      if (arrived.length && turn?.id != null && turnSession) {
        detailIds.add(String(turn.id));
        const existing = messageForTurn(turnSession, turn.id);
        if (existing) {
          const settledTurn = turn.session_id ? turn : { ...turn, session_id: turnSession };
          settleDrawnRow(existing, settledTurn);
          if (existing.classList.contains("assistant") && settledTurn.reflection) {
            attachReflectionControls(existing, settledTurn.reflection);
          }
          if (persona && !existing.dataset.persona) existing.dataset.persona = persona;
          moveRowWithAttachments(existing, Number.isSafeInteger(turn.presentation_seq));
          continue;
        }
      }
      addMessage(turn.role, turn.text, turn.language, turn, persona);
    }
    for (const row of arrived) {
      if (row.isConnected && !detailIds.has(row.dataset.turnId)) moveRowWithAttachments(row, true);
    }
    chat.append(...waiting.filter((row) => row.isConnected && !row.dataset.turnId));
    if (arrived.length) rederiveLanguageDividers();
    drawQueuedMessagesForOpenSession();
    renderKeptPublications();
    reconcileDurableVoiceIntakeHistory(detail.voice_intakes || []);
    landInKeptConversation(sessionId, keptPermit);
    if (focusTurnId != null) {
      const target = chat.querySelector(`.msg[data-turn-id="${CSS.escape(String(focusTurnId))}"]`);
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "center" });
        target.classList.add("msg-focus-flash");
        setTimeout(() => target.classList.remove("msg-focus-flash"), 1800);
      } else {
        returnToReadingPlace(place);
      }
    } else {
      returnToReadingPlace(place);
    }
    if (startVoice) {
      $("composer")?.classList.remove("typing");
      if (autoPlayTurnId != null && speakerOverride) {
        const playSelector = `.msg[data-turn-id="${CSS.escape(String(autoPlayTurnId))}"] button.play-button`;
        requestAnimationFrame(() => {
          if (openSessionId !== sessionId) return;
          const playBtn = chat.querySelector(playSelector);
          if (playBtn instanceof HTMLButtonElement && !playBtn.disabled) playBtn.click();
        });
      }
      if (preferredVoiceMode() === "hands-free") {
        const hfBtn = $("hands-free");
        if (hfBtn && hfBtn.getAttribute("aria-pressed") !== "true") hfBtn.click();
      }
    }
  } catch (error) {
    if (sequence !== conversationReadSequence) return;
    if (error?.name === "AbortError") {
      removeTranscriptSkeleton();
      return;
    }
    // Never stored, but this page kept recordings for it: it opens empty, as the
    // server will open it, and its recordings stay its own.
    if (isDeletedConversationError(error)) noteKeptConversation(sessionId, {title: "", deleted: true});
    else if (error?.status === 404 && !peerConnectionId && holdsKeptWork(sessionId)) {
      clearTranscriptSkeleton();
      setOpenSession(sessionId);
      landInKeptConversation(sessionId, keptPermit);
      return;
    }
    console.error("[conversation read failed]", error);
    if (keepReadingConversation(sessionId, sequence, error, () => {
      void readConversation(sessionId, { keptPermit, again: true });
    })) return;
    if (keptPermit && keptOpen === keptPermit) keptOpen = null;
    showTranscriptRetry(() => { void readConversation(sessionId); });
  }
}

function setHistoryVisible(open) {
  if (open) {
    keptOpen = null;
    setWorkspaceVisible(false);
    void window.Sessions?.open();
  } else {
    window.Sessions?.close();
  }
}

let workspaceFromMore = false;

let workspaceLoading = Promise.resolve();
function setWorkspaceVisible(open, visit = true) {
  if (!open) flushSettingsAutosave();
  workspace.hidden = !open;
  if (!open) MemorySurface.invalidateTranslations();
  document.documentElement.classList.toggle("memory-open", open);
  if (open) {
    window.Sessions?.close();
    const back = window.TherapyMore?.attachBack?.(workspace, {
      header: workspace.querySelector(".workspace-header"),
      onBack: () => setWorkspaceVisible(false),
    });
    workspaceFromMore = Boolean(back);
  } else {
    for (const stale of workspace.querySelectorAll(".workspace-header [data-more-back]")) {
      stale.remove();
    }
    if ($("model-detail")?.open) $("model-detail").close();
    if (workspaceFromMore) {
      workspaceFromMore = false;
      window.TherapyMore?.notifySectionClosed?.();
    }
  }
  chat.hidden = open;
  $("composer").hidden = open;
  if (open) {
    workspaceTries.stop();
    workspaceLoading = loadWorkspace(visit);
  }
}

// Talk pressed while a reply is heard: the speaker would run into the recording,
// and Android's echo canceller then removes the owner's words along with it. The
// downlink is muted, not paused, so the next reply still starts by itself. The
// server cuts the reply itself when the turn's begin reaches it.
let talkSilencesReplies = false;
let talkContact = null;
// The owner paused Luna's live reply, or played a message over it.
let pauseSilencesReply = false;

function silenceRepliesForTalk(token) {
  talkContact = token;
  talkSilencesReplies = true;
  botAudio.muted = true;
  markLivePlayoutInaudible();
  window.Companion?.stopPlayback?.();
}

function endTalkContact(token) {
  if (talkContact !== token) return;
  talkContact = null;
  queueMicrotask(restoreRepliesAfterTalk);
}

function clearTalkContactForHide() {
  if (talkContact === null) return;
  talkContact = null;
  if (talkSilencesReplies && !(pushToTalk && window.VoiceDock?.isLatched?.())) {
    talkSilencesReplies = false;
    applySpeaker();
  }
}

// A latched tap is still recording after its contact ends.
function restoreRepliesAfterTalk() {
  if (!talkSilencesReplies || talkContact !== null
    || (pushToTalk && $("mic").getAttribute("aria-pressed") === "true")) return;
  talkSilencesReplies = false;
  applySpeaker();
}

// On the document, not the halo: the halo's listeners belong to the one dock mounted.
{
  const mic = $("mic");
  const onMic = (event) => event.target instanceof Node && mic.contains(event.target);
  document.addEventListener("pointerdown", (event) => {
    if (onMic(event) && event.isPrimary && event.button === 0) {
      primePlaybackElements();
      micNoticeVisibleAtPress = isMicrophoneNoticeVisible();
      silenceRepliesForTalk(event.pointerId);
    }
  }, true);
  document.addEventListener("keydown", (event) => {
    if (onMic(event) && !event.repeat && (event.key === "Enter" || event.key === " ")) {
      primePlaybackElements();
      micNoticeVisibleAtPress = isMicrophoneNoticeVisible();
      silenceRepliesForTalk(event.key);
    }
  }, true);
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
    document.addEventListener(type, (event) => endTalkContact(event.pointerId));
  }
  document.addEventListener("keyup", (event) => endTalkContact(event.key));
  // Bubbling, so the dock has already taken the press (preventDefault) or ended the
  // recording (aria-pressed) by the time these read it.
  let micListeningBeforeRelease = false;
  // A tap that stops a latched recording buzzes on its release only.
  document.addEventListener("pointerdown", (event) => {
    if (onMic(event) && event.defaultPrevented
      && mic.getAttribute("aria-pressed") !== "true") window.Cues?.buzzPress?.();
  });
  const abandonPressUnlessRecording = () => {
    if (mic.getAttribute("aria-pressed") !== "true" && Turn.state !== Turn.STATES.CAPTURING) {
      window.Cues?.clearPress?.();
    }
  };
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
    document.addEventListener(type, (event) => {
      if (onMic(event)) abandonPressUnlessRecording();
    });
  }
  document.addEventListener("pointerup", (event) => {
    if (onMic(event)) micListeningBeforeRelease = mic.getAttribute("aria-pressed") === "true";
  }, true);
  document.addEventListener("pointerup", (event) => {
    if (onMic(event) && event.defaultPrevented && micListeningBeforeRelease
      && mic.getAttribute("aria-pressed") === "false") window.Cues?.buzzRelease?.();
  });
  document.addEventListener("focusout", (event) => {
    if (onMic(event) && typeof talkContact === "string") endTalkContact(talkContact);
  });
  new MutationObserver(() => {
    restoreRepliesAfterTalk();
    abandonPressUnlessRecording();
    if (mic.getAttribute("aria-pressed") === "true") dismissHoldToTalkHint();
  }).observe(mic, { attributes: true, attributeFilter: ["aria-pressed"] });
  const micNotice = $("microphone-notice");
  if (micNotice) {
    new MutationObserver(() => {
      if (!micNotice.classList.contains("sr-only")) dismissHoldToTalkHint();
    }).observe(micNotice, { attributes: true, attributeFilter: ["class"] });
  }
  const textToggle = $("text-toggle");
  document.addEventListener("click", (event) => {
    if (textToggle && event.target instanceof Node && textToggle.contains(event.target)) {
      dismissHoldToTalkHint();
    }
  }, true);
  document.addEventListener("therapy:hands-free", (event) => {
    if (event.detail?.enabled) dismissHoldToTalkHint();
  });
}

function applySpeaker() {
  const on = speakerOverride;
  botAudio.muted = !on || isHardLocked() || talkSilencesReplies || pauseSilencesReply || silencingTurnId !== null;
  markLivePlayoutInaudible();
  const button = $("speaker");
  button.setAttribute("aria-pressed", String(on));
  button.querySelector("use")?.setAttribute("href", on ? "#i-speaker" : "#i-mute");
  const label = window.I18n?.t(on ? "muteVoice" : "unmuteVoice") || "Voice replies";
  button.setAttribute("aria-label", label);
  button.setAttribute("title", label);
}

// Hands-free asks for louder, longer speech before it opens a turn over a reply the speaker is playing,
// and lowers the reply while a candidate is being confirmed instead of cutting it.
let replyPlaying = false;
let replyDuckRamp = null;
// A confirmed barge-in keeps the reply lowered until it ends; only a candidate that fails restores it.
let bargeInConfirmed = false;

const SILENT_BOT_PRIME_WAV = "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";
let botAudioPrimed = false;
let botAudioPrimeToken = null;
const appMediaSession = typeof CaptureV62?.createMediaSession === "function"
  ? CaptureV62.createMediaSession()
  : null;

function primePlaybackElements() {
  window.Companion?.primePlaybackAudio?.();
  if (botAudioPrimed || botAudio.srcObject) return;
  botAudio.dataset.priming = "true";
  const wasMuted = botAudio.muted;
  botAudio.muted = true;
  botAudio.src = SILENT_BOT_PRIME_WAV;
  try {
    const started = botAudio.play();
    if (started && typeof started.catch === "function") started.catch(() => {});
    botAudio.pause();
  } catch (_) { /* Autoplay policy or stub audio element. */ }
  botAudio.removeAttribute("src");
  try { botAudio.load(); } catch (_) { /* stub audio element */ }
  delete botAudio.dataset.priming;
  botAudio.muted = wasMuted;
  applySpeaker();
  botAudioPrimed = true;
}

function syncAudioSessionType() {
  const session = navigator.audioSession;
  if (!session || typeof session !== "object") return;
  let desired = "auto";
  if (!isHardLocked() && (pc || peerConnectionId || connectionAttempt || replyPlaying || window.Companion?.isPlayingArchived?.())) {
    const capturing = Boolean(
      micTrack?.readyState === "live"
      && (!pushToTalk || window.VoiceDock?.isLatched?.() || nativeGesture !== null || captureActive)
    );
    desired = capturing ? "play-and-record" : "playback";
  }
  try {
    if (session.type !== desired) session.type = desired;
  } catch { /* Unsupported AudioSession type on this platform. */ }
}

function syncMediaSessionState() {
  syncAudioSessionType();
  if (!appMediaSession) return;
  const active = Boolean(pc || peerConnectionId || replyPlaying || window.Companion?.isPlayingArchived?.());
  if (!active || isHardLocked()) {
    appMediaSession.clear();
    return;
  }
  const companionName = window.Companion?.displayName?.() || "TheraPy";
  appMediaSession.sync(
    {
      title: companionName,
      artist: "TheraPy",
      artwork: [
        { src: "/icon-192.png", sizes: "192x192", type: "image/png" },
        { src: "/icon-512.png", sizes: "512x512", type: "image/png" },
      ],
    },
    {
      play: () => {
        if (isHardLocked()) return;
        pauseSilencesReply = false;
        if (!speakerOverride) {
          speakerOverride = true;
          sendSpeakerOverride();
        }
        applySpeaker();
        const resumedArchived = window.Companion?.resumePlayback?.() === true;
        if (!resumedArchived) {
          playLiveReplies();
          void drainOwedArchivedReplies();
        }
        syncMediaSessionState();
      },
      pause: () => {
        window.Companion?.stopPlayback?.();
        pauseSilencesReply = true;
        applySpeaker();
        syncMediaSessionState();
      },
      stop: () => {
        suppressActiveLiveRepliesByUser();
        window.Companion?.releasePlayback?.();
        owedArchivedReplyQueue.length = 0;
        queuedArchivedReplyKeys.clear();
        currentlyPlayingArchivedKey = null;
        pauseSilencesReply = true;
        applySpeaker();
        syncMediaSessionState();
      },
    },
  );
  const playingNow = Boolean(
    replyPlaying
    || window.Companion?.isPlayingArchived?.()
    || (botAudio.srcObject && !botAudio.paused && !botAudio.muted && Turn.state === Turn.STATES.ANSWERING)
  );
  appMediaSession.setPlaybackState(playingNow ? "playing" : "paused");
}

function syncReplyPlaying() {
  const silentPeer = Boolean(botAudio.srcObject && !botAudioIsAudible());
  const playing = Boolean(speakerOverride && !botAudio.muted
    && (Turn.state === Turn.STATES.ANSWERING || window.Companion?.isPlaying?.({ silentPeer })));
  if (playing !== replyPlaying) {
    replyPlaying = playing;
    bargeInConfirmed = false;
    if (!playing) duckReply(false);
    captureRuntime?.meterPolicy({replyPlaying});
    if (playing && document.hidden) window.TherapyAccountGate?.noteBackgroundActivity?.();
    if (!playing) void drainOwedArchivedReplies();
  }
  syncMediaSessionState();
}

// An iPhone refuses to start sound outside a touch unless the microphone is on, and stops it while
// the app is away. Asked once, as the call connects, a refused player left every reply silent.
// Background tabs keep live replies audible without gating on visibilityState === "visible".
function playLiveReplies() {
  if (!botAudio.srcObject || !botAudio.paused || botAudio.dataset.priming === "true" || isHardLocked()) return;
  const started = botAudio.play();
  window.Companion?.liveRepliesRestarting?.(started);
  started?.catch(() => {
    markAllActiveLivePlayoutsInaudible();
  });
}

function duckReply(ducked) {
  const target = ducked ? 0.25 : 1;
  clearInterval(replyDuckRamp);
  replyDuckRamp = setInterval(() => {
    const before = botAudio.volume;
    const step = target - before;
    botAudio.volume = Math.abs(step) <= 0.15 ? target : before + Math.sign(step) * 0.15;
    if (botAudio.volume === target || botAudio.volume === before) {
      clearInterval(replyDuckRamp);
      replyDuckRamp = null;
    }
  }, 20);
}

Turn.subscribe(syncReplyPlaying);
Transport.subscribe(syncReplyPlaying);
botAudio.addEventListener("volumechange", syncReplyPlaying);
for (const type of ["play", "pause", "ended", "emptied"]) document.addEventListener(type, syncReplyPlaying, true);

function sendSpeakerOverride(enabled = speakerOverride) {
  if (!isActiveChannel()) return;
  channel.send(JSON.stringify({ type: "voice_replies", enabled }));
}

// A held turn is one whole message. Pausing mid-sentence to find a word is
// normal here, and at the pipeline's 1.2s endpoint it reads as end-of-turn:
// the companion answers halfway through and talks over the rest. While the
// button is held we ask the pipeline to stop endpointing; release restores it.
// Tap and hands-free are untouched — there, fast turn-taking is the point.
let turnHoldActive = false;

function sendTurnHold(active) {
  if (active === turnHoldActive) return; // coalesce; teardown paths overlap
  turnHoldActive = active;
  if (!isActiveChannel()) return;
  channel.send(JSON.stringify({ type: "turn_hold", active }));
}

function releaseTurnHold() {
  // Cheap to repeat and safe to call on any teardown path. If it never lands
  // (socket already gone) the server's own lease expires — see _TurnHoldLease.
  sendTurnHold(false);
}

// Hands-free: the owner is speaking. Said on the data channel the moment the onset is
// admitted, never behind the recording's upload, and renewed while they go on, so a
// reply the server has not yet recorded waits for them (`UserFloorLease`). A lease:
// unrenewed, the server lets it lapse.
const USER_SPEAKING_HEARTBEAT_MS = 2000;
const MANUAL_HANDOFF_LIMIT_MS = 45000; // Server FLOOR_HOLD_CHAIN_CAP_S after release.
let userSpeaking = null;
// The reply playing when the owner started speaking again is silenced. Not
// `talkSilencesReplies`: in hands-free the mic stays pressed, so that one would
// never be restored.
let silencingTurnId = null;
// When the live reply now playing started, while one is.
let liveReplyStartedAt = null;
// Durable voice notices that came due while the owner was speaking again.
const voiceNoticesDeferred = new Map();

// Multi-slot live playout tracking, audible-start/completion proofs, and owed-turn archived fallback.
const activeLivePlayouts = new Map();
const liveAudibleStarted = new Set();
const liveAudibleCompleted = new Set();
const archivedAudibleStarted = new Set();
const archivedAudibleCompleted = new Set();
const userSuppressedReplyKeys = new Set();
const userSuppressedStreamIds = new Set();
const userSuppressedExecutionIds = new Set();
const streamIdToPlayoutKey = new Map();
const executionIdToPlayoutKey = new Map();
const completedUnboundPlayouts = new Map();
let currentSoundingPlayoutKey = null;
const thisPageOwedClientTurnIds = new Set();
const thisPageOwedUserRowIds = new Set();
const thisPageOwedAssistantTurnIds = new Set();
const owedArchivedReplyQueue = [];
const queuedArchivedReplyKeys = new Set();
const pendingHiddenLandingWaiters = new Map();
let currentlyPlayingArchivedKey = null;
let drainingArchivedReplies = false;

// A background peer can stop delivering events before it reports a disconnect.
// Only look for replies to this page's recent sends in the current conversation.
const pendingSpokenReplies = new Map();
let replyReadTimer = null;
let replyRead = null;

function pruneSpokenReplies() {
  for (const [key, pending] of pendingSpokenReplies) {
    if (pending.until <= Date.now() || (pending.generation && pending.generation !== activeTranscriptGeneration)) {
      pendingSpokenReplies.delete(key);
    }
  }
}

function expectSpokenReply(id) {
  pruneSpokenReplies();
  pendingSpokenReplies.set(id, {
    generation: activeTranscriptGeneration, until: Date.now() + REPLY_VOICE_HORIZON_MS,
  });
  scheduleHiddenReplyRead();
}

function stopHiddenReplyRead() {
  clearTimeout(replyReadTimer);
  replyReadTimer = null;
  replyRead?.abort();
  replyRead = null;
}

function scheduleHiddenReplyRead() {
  if (replyReadTimer !== null || replyRead || !document.hidden || !openSessionId
      || isHardLocked() || backgroundIdleDeparted || !pendingSpokenReplies.size) return;
  replyReadTimer = setTimeout(readHiddenReplies, DURABLE_VOICE_RECONCILE_INTERVAL_MS);
}

async function readHiddenReplies() {
  replyReadTimer = null;
  pruneSpokenReplies();
  if (!document.hidden || !openSessionId || isHardLocked() || backgroundIdleDeparted
      || !pendingSpokenReplies.size) return;
  if (!speakerOverride || pauseSilencesReply || userSpeaking || window.Companion?.isPlayingArchived?.()
      || window.Companion?.hasActiveLiveSpeaking?.()) {
    scheduleHiddenReplyRead();
    return;
  }
  const session = openSessionId;
  const view = conversationViewGeneration;
  const generation = activeTranscriptGeneration;
  const controller = transcriptReadLifetime(session);
  replyRead = controller;
  const timer = setTimeout(() => controller.abort(), DURABLE_VOICE_STATUS_TIMEOUT_MS);
  try {
    // REST can return the words before the audio without an audio_pending flag.
    // Name that row on subsequent delta reads even after its words are drawn.
    const answers = [...pendingSpokenReplies.values()].map(p => p.answerId).filter(Boolean);
    const detail = await readConversationChanges(session, {
      turns: answers, signal: controller.signal, cache: "no-store",
    });
    if (controller.signal.aborted || openSessionId !== session || view !== conversationViewGeneration
        || generation !== activeTranscriptGeneration || isHardLocked() || !document.hidden || backgroundIdleDeparted
        || !speakerOverride || pauseSilencesReply) return;
    pruneSpokenReplies();
    const turns = (detail.turns || []).filter(turn => turn.session_id === session);
    for (const turn of turns) {
      if (turn.role === "user") noteOwedUserRowId(turn.client_turn_id, turn.id);
    }
    const questions = new Set([...pendingSpokenReplies.values()].map(p => p.rowId).filter(Boolean));
    const owed = turns.filter(turn => turn.role === "user"
      ? pendingSpokenReplies.has(turn.client_turn_id)
      : questions.has(turn.answers_turn_id)
        || turn.reply_to_voice_turn_ids?.some(id => pendingSpokenReplies.has(id)));
    reconcileCanonicalVoiceTurns(owed);
  } catch {
    // The next read or peer recovery can still deliver the answer.
  } finally {
    clearTimeout(timer);
    controller.abort();
    if (replyRead === controller) replyRead = null;
    scheduleHiddenReplyRead();
  }
}

function noteOwedUserRowId(clientTurnId, rowId) {
  if (!clientTurnId || !Number.isSafeInteger(Number(rowId))) return;
  if (thisPageOwedClientTurnIds.has(clientTurnId)) {
    rememberBounded(thisPageOwedUserRowIds, Number(rowId));
    const pending = pendingSpokenReplies.get(clientTurnId);
    if (pending) {
      pending.generation ??= activeTranscriptGeneration;
      pending.rowId = Number(rowId);
    }
  }
}

function noteArchivedReplyStarted(sessionId, turnId) {
  const key = playoutTurnKey(sessionId, activeTranscriptGeneration || "", turnId);
  if (!key) return;
  currentlyPlayingArchivedKey = key;
  queuedArchivedReplyKeys.delete(key);
  const idx = owedArchivedReplyQueue.findIndex((item) => item.key === key);
  if (idx >= 0) owedArchivedReplyQueue.splice(idx, 1);
  rememberBounded(archivedAudibleStarted, key);
  notifyHiddenLandingWaiters();
}

function suppressActiveLiveRepliesByUser() {
  if (currentlyPlayingArchivedKey) {
    rememberBounded(userSuppressedReplyKeys, currentlyPlayingArchivedKey);
  }
  const activeArchived = window.Companion?.currentPlaybackTurn?.();
  if (activeArchived?.sessionId && activeArchived?.turnId) {
    const archivedKey = playoutTurnKey(
      activeArchived.sessionId,
      activeTranscriptGeneration || "",
      activeArchived.turnId,
    );
    if (archivedKey) rememberBounded(userSuppressedReplyKeys, archivedKey);
  }
  for (const playout of activeLivePlayouts.values()) {
    const key = playoutTurnKey(
      playout.sessionId,
      playout.ownerGeneration || activeTranscriptGeneration,
      playout.answerTurnId,
    );
    if (key) rememberBounded(userSuppressedReplyKeys, key);
    if (playout.streamId) rememberBounded(userSuppressedStreamIds, playout.streamId);
    if (playout.executionId) rememberBounded(userSuppressedExecutionIds, playout.executionId);
  }
}

function rememberBounded(set, value, max = 256) {
  if (!value) return;
  set.add(value);
  if (set.size > max) set.delete(set.values().next().value);
}

function playoutTurnKey(sessionId, ownerGeneration, answerTurnId) {
  if (!sessionId || !Number.isSafeInteger(Number(answerTurnId)) || Number(answerTurnId) <= 0) return null;
  return `${sessionId}:${ownerGeneration || ""}:${Number(answerTurnId)}`;
}

function clearLivePlayoutTracking() {
  activeLivePlayouts.clear();
  streamIdToPlayoutKey.clear();
  executionIdToPlayoutKey.clear();
  completedUnboundPlayouts.clear();
  currentSoundingPlayoutKey = null;
}

function removePlayoutEntry(playout) {
  if (!playout) return;
  activeLivePlayouts.delete(playout.key);
  if (playout.streamId && streamIdToPlayoutKey.get(playout.streamId) === playout.key) {
    streamIdToPlayoutKey.delete(playout.streamId);
  }
  if (playout.executionId && executionIdToPlayoutKey.get(playout.executionId) === playout.key) {
    executionIdToPlayoutKey.delete(playout.executionId);
  }
  if (currentSoundingPlayoutKey === playout.key) currentSoundingPlayoutKey = null;
}

function dropActiveLivePlayout({ executionId = null, streamId = null, turnId = null, discarded = false } = {}) {
  const key = (executionId && executionIdToPlayoutKey.get(executionId))
    || (executionId && activeLivePlayouts.has(executionId) ? executionId : null)
    || (streamId && streamIdToPlayoutKey.get(streamId))
    || (streamId && activeLivePlayouts.has(streamId) ? streamId : null)
    || (turnId ? `turn:${turnId}` : null);
  const entry = (key && activeLivePlayouts.get(key))
    || (turnId ? findActivePlayoutForTurn(openSessionId, Number(turnId)) : null);
  if (entry) {
    if (discarded) entry.wasInterrupted = true;
    removePlayoutEntry(entry);
  }
  if (discarded) {
    if (streamId) completedUnboundPlayouts.delete(streamId);
    if (executionId) completedUnboundPlayouts.delete(executionId);
    void drainOwedArchivedReplies();
  }
}

function livePlayoutInaudible() {
  return isHardLocked() || !speakerOverride || talkSilencesReplies || pauseSilencesReply || silencingTurnId !== null
    || botAudio.muted || botAudio.volume === 0 || botAudio.paused || botAudio.dataset.priming === "true"
    || botAudio.srcObject?.getAudioTracks().some(track => track.muted);
}

function markAllActiveLivePlayoutsInaudible() {
  for (const playout of activeLivePlayouts.values()) {
    playout.wasInaudible = true;
  }
}

function markLivePlayoutInaudible() {
  if (botAudio.dataset.priming === "true") return;
  if (livePlayoutInaudible()) markAllActiveLivePlayoutsInaudible();
}

function noteLivePlayoutStopped() {
  if (botAudio.dataset.priming === "true") return;
  markAllActiveLivePlayoutsInaudible();
  // An OS pause/mute mid-sentence leaves the reply eligible for archived recovery.
  void drainOwedArchivedReplies();
}

function interruptLivePlayout(connection = pc) {
  for (const playout of activeLivePlayouts.values()) {
    if (playout.connection === connection) playout.wasInterrupted = true;
  }
}

botAudio.addEventListener("volumechange", markLivePlayoutInaudible);
botAudio.addEventListener("pause", noteLivePlayoutStopped);
botAudio.addEventListener("mute", noteLivePlayoutStopped);

async function inboundAudioSamples(connection) {
  try {
    const report = await connection.getStats();
    const streams = [...report.values()].filter(stat => stat.type === "inbound-rtp" && stat.kind === "audio");
    if (streams.length !== 1) return null;
    const { id, codecId, totalSamplesReceived: received, concealedSamples: concealed, totalAudioEnergy: energy } = streams[0];
    const rate = report.get(codecId)?.clockRate;
    if (!id || !codecId || !Number.isFinite(rate) || rate <= 0
      || !Number.isSafeInteger(received) || !Number.isSafeInteger(concealed)
      || concealed < 0 || received < concealed) return null;
    return { id, codecId, rate, received, concealed, energy };
  } catch {
    return null;
  }
}

function samplesShowAudibleProgress(start, current) {
  if (!start || !current || current.id !== start.id || current.codecId !== start.codecId
    || current.rate !== start.rate) return false;
  const received = current.received - start.received;
  const concealed = current.concealed - start.concealed;
  if (received <= 0 || concealed < 0 || received <= concealed) return false;
  // Require positive audio energy growth so silent RTP frames never spoof audible speech.
  if (!Number.isFinite(start.energy) || !Number.isFinite(current.energy) || current.energy <= start.energy) {
    return false;
  }
  return true;
}

function recordAudibleStart(playout) {
  if (!playout || playout.wasInaudible || playout.wasInterrupted || livePlayoutInaudible()) return false;
  playout.audibleStarted = true;
  const key = playoutTurnKey(playout.sessionId, playout.ownerGeneration, playout.answerTurnId);
  if (key) rememberBounded(liveAudibleStarted, key);
  return true;
}

function bindPlayoutTurnId(streamId, executionId, sessionId, answerTurnId, ownerGeneration) {
  if (!Number.isSafeInteger(answerTurnId) || answerTurnId <= 0) return;
  const suppressedByStream = Boolean(
    (streamId && userSuppressedStreamIds.has(streamId))
    || (executionId && userSuppressedExecutionIds.has(executionId))
  );
  if (suppressedByStream) {
    const sKey = playoutTurnKey(sessionId || openSessionId, ownerGeneration || activeTranscriptGeneration, answerTurnId);
    if (sKey) rememberBounded(userSuppressedReplyKeys, sKey);
  }
  const unbound = (streamId && completedUnboundPlayouts.get(streamId))
    || (executionId && completedUnboundPlayouts.get(executionId))
    || null;
  if (unbound && (!sessionId || unbound.sessionId === sessionId)) {
    if (unbound.streamId) completedUnboundPlayouts.delete(unbound.streamId);
    if (unbound.executionId) completedUnboundPlayouts.delete(unbound.executionId);
    const gen = unbound.ownerGeneration || ownerGeneration || activeTranscriptGeneration || "";
    const turnKey = playoutTurnKey(unbound.sessionId, gen, answerTurnId);
    if (turnKey) {
      if (suppressedByStream || (unbound.streamId && userSuppressedStreamIds.has(unbound.streamId))
        || (unbound.executionId && userSuppressedExecutionIds.has(unbound.executionId))) {
        rememberBounded(userSuppressedReplyKeys, turnKey);
      }
      if (unbound.audibleStarted) rememberBounded(liveAudibleStarted, turnKey);
      rememberBounded(liveAudibleCompleted, turnKey);
    }
    if (window.PresentationReceipts?.enabled) {
      window.PresentationReceipts.liveAudioCompleted({
        sessionId: unbound.sessionId,
        answerTurnId,
        ownerGeneration: gen,
      });
    }
    notifyHiddenLandingWaiters();
    return;
  }
  const key = (executionId && executionIdToPlayoutKey.get(executionId))
    || (executionId && activeLivePlayouts.has(executionId) ? executionId : null)
    || (streamId && streamIdToPlayoutKey.get(streamId))
    || null;
  if (!key) return;
  const playout = activeLivePlayouts.get(key);
  if (!playout || (sessionId && playout.sessionId !== sessionId)) return;
  playout.answerTurnId = answerTurnId;
  if (ownerGeneration && !playout.ownerGeneration) playout.ownerGeneration = ownerGeneration;
  const turnKey = playoutTurnKey(playout.sessionId, playout.ownerGeneration, answerTurnId);
  if (turnKey && playout.audibleStarted) rememberBounded(liveAudibleStarted, turnKey);
  if (turnKey && playout.audibleCompleted) rememberBounded(liveAudibleCompleted, turnKey);
  if (turnKey && (playout.audibleStarted || playout.audibleCompleted)) notifyHiddenLandingWaiters();
}

function resolvePlayoutEntry({ executionId = null, streamId = null, sessionId = null, turnId = null }) {
  const keys = [
    executionId && executionIdToPlayoutKey.get(executionId),
    executionId,
    streamId && streamIdToPlayoutKey.get(streamId),
    streamId,
    turnId ? `turn:${turnId}` : null,
  ];
  for (const candidate of keys) {
    if (candidate && activeLivePlayouts.has(candidate)) return activeLivePlayouts.get(candidate);
  }
  if (sessionId && turnId) return findActivePlayoutForTurn(sessionId, turnId);
  return null;
}

function noteLiveSpeakingSounding(msg) {
  const sessionId = typeof msg.session_id === "string" && msg.session_id ? msg.session_id : openSessionId;
  const executionId = typeof msg.execution_id === "string" && msg.execution_id ? msg.execution_id : null;
  const streamId = typeof msg.stream_id === "string" && msg.stream_id ? msg.stream_id : null;
  const turnId = Number.isSafeInteger(msg.id) && msg.id > 0 ? msg.id : null;
  if (!sessionId || !pc || !channel) return;
  let playout = resolvePlayoutEntry({ executionId, streamId, sessionId, turnId });
  if (!playout) {
    const key = executionId || streamId || (turnId ? `turn:${turnId}` : null);
    if (!key) return;
    playout = {
      key,
      sessionId,
      answerTurnId: turnId,
      ownerGeneration: activeTranscriptGeneration || "",
      executionId,
      streamId,
      connection: pc,
      dataChannel: channel,
      startedMonoMs: performance.now(),
      wasInaudible: Boolean(livePlayoutInaudible()),
      wasInterrupted: Boolean(userSpeaking || pc.connectionState !== "connected" || isHardLocked()),
      samplesAtStart: inboundAudioSamples(pc),
      soundingSamplesAtStart: null,
      ending: false,
      sounding: true,
      audibleStarted: false,
      audibleCompleted: false,
    };
    activeLivePlayouts.set(key, playout);
    if (activeLivePlayouts.size > 16) removePlayoutEntry(activeLivePlayouts.values().next().value);
  } else {
    playout.sounding = true;
    if (turnId && !playout.answerTurnId) playout.answerTurnId = turnId;
    if (executionId && !playout.executionId) playout.executionId = executionId;
    if (streamId && !playout.streamId) playout.streamId = streamId;
  }
  playout.soundingSamplesAtStart = inboundAudioSamples(playout.connection);
  currentSoundingPlayoutKey = playout.key;
  if (streamId) streamIdToPlayoutKey.set(streamId, playout.key);
  if (executionId) executionIdToPlayoutKey.set(executionId, playout.key);
}

async function finishLivePlayout(playout, minimumMs) {
  const { connection, dataChannel, samplesAtStart, soundingSamplesAtStart, sessionId, answerTurnId, ownerGeneration } = playout;
  const ownsSoundingAtEnd = playout.sounding === true && currentSoundingPlayoutKey === playout.key;
  const [start, soundingStart, end] = await Promise.all([
    samplesAtStart,
    soundingSamplesAtStart ?? Promise.resolve(null),
    inboundAudioSamples(connection),
  ]);
  removePlayoutEntry(playout);
  if (playout.wasInaudible || playout.wasInterrupted || livePlayoutInaudible()
    || connection !== pc || !isActiveChannel(dataChannel) || connection.connectionState !== "connected"
    || sessionId !== openSessionId || (activeTranscriptGeneration && ownerGeneration && ownerGeneration !== activeTranscriptGeneration)
    || !start || !end || end.id !== start.id || end.codecId !== start.codecId || end.rate !== start.rate) {
    void drainOwedArchivedReplies();
    return;
  }
  const received = end.received - start.received;
  const concealed = end.concealed - start.concealed;
  if (received < minimumMs * end.rate / 1000 || concealed < 0 || received <= concealed) {
    void drainOwedArchivedReplies();
    return;
  }
  // A live track can keep receiving silence between answers.
  if (Number.isFinite(start.energy) && Number.isFinite(end.energy) && end.energy <= start.energy) {
    void drainOwedArchivedReplies();
    return;
  }
  // Only promote into hidden Push-suppression `liveAudibleStarted` when this exact reply
  // owned transport sounding output AND showed positive energy growth AFTER sounding onset.
  const verifiedHiddenAudible = ownsSoundingAtEnd && samplesShowAudibleProgress(soundingStart, end);
  if (verifiedHiddenAudible) playout.audibleStarted = true;
  playout.audibleCompleted = true;
  const gen = ownerGeneration || activeTranscriptGeneration || "";
  const turnKey = playoutTurnKey(sessionId, gen, playout.answerTurnId ?? answerTurnId);
  if (turnKey) {
    if (verifiedHiddenAudible) rememberBounded(liveAudibleStarted, turnKey);
    rememberBounded(liveAudibleCompleted, turnKey);
    if (window.PresentationReceipts?.enabled) {
      window.PresentationReceipts.liveAudioCompleted({
        sessionId,
        answerTurnId: playout.answerTurnId ?? answerTurnId,
        ownerGeneration: gen,
      });
    }
    notifyHiddenLandingWaiters();
  } else if (playout.streamId || playout.executionId) {
    // Streamed reply finished transport playout before `_bind()` / `transcript` delivered turn_id.
    const record = {
      sessionId,
      ownerGeneration: gen,
      streamId: playout.streamId,
      executionId: playout.executionId,
      audibleStarted: verifiedHiddenAudible,
    };
    if (playout.streamId) completedUnboundPlayouts.set(playout.streamId, record);
    if (playout.executionId) completedUnboundPlayouts.set(playout.executionId, record);
    if (completedUnboundPlayouts.size > 32) {
      completedUnboundPlayouts.delete(completedUnboundPlayouts.keys().next().value);
    }
  }
  void drainOwedArchivedReplies();
}

function handleLivePlayout(message, connection, dataChannel) {
  const {
    session_id: sessionId,
    answer_turn_id: rawTurnId,
    owner_generation: ownerGeneration,
    execution_id: rawExecutionId,
    stream_id: rawStreamId,
  } = message;
  const answerTurnId = Number.isSafeInteger(rawTurnId) && rawTurnId > 0 ? rawTurnId : null;
  const executionId = typeof rawExecutionId === "string" && rawExecutionId ? rawExecutionId : null;
  const streamId = typeof rawStreamId === "string" && rawStreamId ? rawStreamId : null;
  if (sessionId !== openSessionId || !sessionId
    || typeof ownerGeneration !== "string" || !ownerGeneration || !acceptsTranscriptEvent(message)
    || !isActiveChannel(dataChannel)) return;
  if (message.phase === "start" && answerTurnId === null && !executionId && !streamId) return;
  const existing = resolvePlayoutEntry({ executionId, streamId, sessionId, turnId: answerTurnId });
  const key = existing?.key
    || executionId
    || streamId
    || (answerTurnId !== null ? `turn:${answerTurnId}` : null);
  if (!key) return;
  const samePeer = existing?.connection === connection && existing.dataChannel === dataChannel;
  const sameAnswer = samePeer && existing.sessionId === sessionId
    && (!existing.ownerGeneration || existing.ownerGeneration === ownerGeneration);
  if (message.phase === "start") {
    if (pauseSilencesReply && !isHardLocked()) {
      pauseSilencesReply = false;
      applySpeaker();
    }
    if (sameAnswer && !existing.ending) {
      if (answerTurnId && !existing.answerTurnId) existing.answerTurnId = answerTurnId;
      if (executionId && !existing.executionId) existing.executionId = executionId;
      if (streamId && !existing.streamId) existing.streamId = streamId;
      existing.ownerGeneration = ownerGeneration;
      if (streamId) streamIdToPlayoutKey.set(streamId, existing.key);
      if (executionId) executionIdToPlayoutKey.set(executionId, existing.key);
      return;
    }
    const entry = {
      key,
      sessionId,
      answerTurnId,
      ownerGeneration,
      executionId,
      streamId,
      connection,
      dataChannel,
      startedMonoMs: performance.now(),
      wasInaudible: Boolean(livePlayoutInaudible()),
      wasInterrupted: Boolean(userSpeaking || connection.connectionState !== "connected" || isHardLocked()),
      samplesAtStart: inboundAudioSamples(connection),
      soundingSamplesAtStart: null,
      ending: false,
      sounding: false,
      audibleStarted: false,
      audibleCompleted: false,
    };
    activeLivePlayouts.set(key, entry);
    if (streamId) streamIdToPlayoutKey.set(streamId, key);
    if (executionId) executionIdToPlayoutKey.set(executionId, key);
    if (activeLivePlayouts.size > 16) removePlayoutEntry(activeLivePlayouts.values().next().value);
  } else if (message.phase === "end" && sameAnswer && !existing.ending) {
    if (answerTurnId && !existing.answerTurnId) existing.answerTurnId = answerTurnId;
    existing.ownerGeneration = ownerGeneration;
    const minimumMs = message.audio_ms * 0.85;
    if (message.completed !== true || !Number.isSafeInteger(message.audio_ms) || message.audio_ms <= 0
      || performance.now() - existing.startedMonoMs < minimumMs) {
      removePlayoutEntry(existing);
      void drainOwedArchivedReplies();
      return;
    }
    existing.ending = true;
    void finishLivePlayout(existing, minimumMs);
  }
}

function findActivePlayoutForTurn(sessionId, turnId) {
  const numeric = Number(turnId);
  for (const playout of activeLivePlayouts.values()) {
    if (playout.sessionId === sessionId && playout.answerTurnId === numeric) return playout;
  }
  return null;
}

function turnHeardAudibly(sessionId, gen, tid) {
  const tKey = playoutTurnKey(sessionId, gen, tid);
  if (!tKey) return false;
  return liveAudibleStarted.has(tKey) || archivedAudibleStarted.has(tKey)
    || archivedAudibleCompleted.has(tKey);
}

async function verifyHiddenLiveAudibleStart(sessionId, turnIds, askedOn, viewGeneration, maxWaitMs = 1400) {
  const gen = activeTranscriptGeneration || "";
  const deadline = performance.now() + Math.max(0, maxWaitMs);
  let checkedOnce = false;
  while (performance.now() < deadline) {
    if (channel !== askedOn || askedOn.readyState !== "open" || conversationViewGeneration !== viewGeneration
      || isHardLocked() || !speakerOverride) {
      return false;
    }
    let allStarted = true;
    for (const tid of turnIds) {
      const tKey = playoutTurnKey(sessionId, gen, tid);
      if (tKey && liveAudibleStarted.has(tKey)) continue;
      const playout = findActivePlayoutForTurn(sessionId, tid);
      // Require this exact reply to be currently sounding on transport output AND show
      // advancing non-concealed samples with positive audio energy after sounding onset.
      if (!playout || !playout.sounding || currentSoundingPlayoutKey !== playout.key
        || playout.wasInaudible || playout.wasInterrupted || livePlayoutInaudible()) {
        allStarted = false;
        continue;
      }
      const baseline = playout.soundingSamplesAtStart || playout.samplesAtStart;
      const statsBudget = Math.max(0, deadline - performance.now());
      if (statsBudget <= 0) return false;
      let statsTimer;
      const statsPair = await Promise.race([
        Promise.all([baseline, inboundAudioSamples(playout.connection)]),
        new Promise((resolve) => { statsTimer = setTimeout(() => resolve(null), statsBudget); }),
      ]);
      clearTimeout(statsTimer);
      if (!statsPair) return false;
      const [start, current] = statsPair;
      if (channel !== askedOn || conversationViewGeneration !== viewGeneration
        || isHardLocked() || !speakerOverride || currentSoundingPlayoutKey !== playout.key) {
        return false;
      }
      if (samplesShowAudibleProgress(start, current) && recordAudibleStart(playout)) {
        continue;
      }
      allStarted = false;
    }
    if (allStarted) return true;
    if (!checkedOnce && !botAudio.srcObject && activeLivePlayouts.size === 0 && !replyPlaying) {
      return false;
    }
    checkedOnce = true;
    const sleepMs = Math.min(120, Math.max(0, deadline - performance.now()));
    if (sleepMs <= 0) return false;
    await new Promise((resolve) => setTimeout(resolve, sleepMs));
  }
  return false;
}

function landingIsOwedByThisPage(landing) {
  let owed = false;
  for (const cid of landing.clientTurnIds || []) {
    if (thisPageOwedClientTurnIds.has(cid)) {
      owed = true;
      break;
    }
  }
  if (!owed) {
    for (const tid of landing.assistantTurnIds || []) {
      const numTid = Number(tid);
      if (Number.isSafeInteger(numTid) && thisPageOwedAssistantTurnIds.has(numTid)) {
        owed = true;
        break;
      }
      const bubble = messageForTurn(landing.sessionId, tid);
      const answersRow = Number(bubble?.dataset?.answersTurnId);
      if (Number.isSafeInteger(answersRow) && thisPageOwedUserRowIds.has(answersRow)) {
        owed = true;
        break;
      }
    }
  }
  if (owed) {
    for (const tid of landing.assistantTurnIds || []) {
      const numTid = Number(tid);
      if (Number.isSafeInteger(numTid)) rememberBounded(thisPageOwedAssistantTurnIds, numTid);
    }
  }
  return owed;
}

function isOwedAssistantTurn(msg) {
  if (!msg || msg.role !== "assistant") return false;
  if (Number.isSafeInteger(msg.id) && thisPageOwedAssistantTurnIds.has(msg.id)) return true;
  if (Array.isArray(msg.reply_to_voice_turn_ids)
    && msg.reply_to_voice_turn_ids.some((cid) => thisPageOwedClientTurnIds.has(cid))) {
    return true;
  }
  if (Number.isSafeInteger(msg.answers_turn_id) && thisPageOwedUserRowIds.has(msg.answers_turn_id)) {
    return true;
  }
  return false;
}

function liveReplySoundingForTurn(sessionId, turnId) {
  const playout = findActivePlayoutForTurn(sessionId, turnId);
  // Also wait while `playout.ending` settles its async completion proof so archived
  // fallback never races a live reply that just finished cleanly.
  if (playout && !playout.wasInaudible && !playout.wasInterrupted && !livePlayoutInaudible()) return true;
  return Boolean(window.Companion?.hasActiveLiveSpeaking?.() && !livePlayoutInaudible());
}

function enqueueOwedArchivedReply(sessionId, turnId, ownerGeneration) {
  const turnKey = playoutTurnKey(sessionId, ownerGeneration || activeTranscriptGeneration, turnId);
  if (!turnKey) return false;
  if (userSuppressedReplyKeys.has(turnKey) || liveAudibleCompleted.has(turnKey)
    || archivedAudibleCompleted.has(turnKey) || currentlyPlayingArchivedKey === turnKey) {
    return false;
  }
  if (queuedArchivedReplyKeys.has(turnKey)) return true;
  queuedArchivedReplyKeys.add(turnKey);
  owedArchivedReplyQueue.push({
    key: turnKey,
    sessionId,
    turnId: String(turnId),
    ownerGeneration: ownerGeneration || activeTranscriptGeneration || "",
  });
  if (owedArchivedReplyQueue.length > 16) {
    const evicted = owedArchivedReplyQueue.shift();
    if (evicted) queuedArchivedReplyKeys.delete(evicted.key);
  }
  return true;
}

function noteDurableAssistantTurn(msg) {
  if (!msg || msg.role !== "assistant" || !Number.isSafeInteger(msg.id)) return;
  if (msg.stream_id || msg.execution_id) {
    bindPlayoutTurnId(msg.stream_id || null, msg.execution_id || null, msg.session_id, msg.id, msg.owner_generation);
  }
  if (Number.isSafeInteger(msg.answers_turn_id) && msg.session_id === openSessionId) {
    const bubble = messageForTurn(msg.session_id, msg.id);
    if (bubble) bubble.dataset.answersTurnId = String(msg.answers_turn_id);
  }
  if (msg.session_id !== openSessionId || !isOwedAssistantTurn(msg)) return;
  for (const [id, pending] of pendingSpokenReplies) {
    if (msg.reply_to_voice_turn_ids?.includes(id)
        || (pending.rowId && msg.answers_turn_id === pending.rowId)) {
      if (msg.has_audio) pendingSpokenReplies.delete(id);
      else pending.answerId = msg.id;
    }
  }
  if (!msg.has_audio) return;
  if (!enqueueOwedArchivedReply(msg.session_id, msg.id, msg.owner_generation)) return;
  if (!liveReplySoundingForTurn(msg.session_id, msg.id)) {
    void drainOwedArchivedReplies();
  }
}

function notifyHiddenLandingWaiters() {
  for (const [landingId, waiter] of [...pendingHiddenLandingWaiters]) {
    const { landing, askedOn, viewGeneration, resolve } = waiter;
    if (landingAckSuperseded(landing, askedOn, viewGeneration) || !landingsAwaitingView.has(landingId)) {
      pendingHiddenLandingWaiters.delete(landingId);
      resolve(false);
      continue;
    }
    const gen = activeTranscriptGeneration || "";
    const allHeard = landing.assistantTurnIds.every((tid) => turnHeardAudibly(landing.sessionId, gen, tid));
    if (allHeard && !isHardLocked() && speakerOverride) {
      pendingHiddenLandingWaiters.delete(landingId);
      resolve(true);
    }
  }
}

document.addEventListener("therapy:archived-playback-ended", (event) => {
  const { sessionId, turnId, audible, skipped } = event.detail || {};
  currentlyPlayingArchivedKey = null;
  if ((audible || skipped) && sessionId && turnId) {
    const key = playoutTurnKey(sessionId, activeTranscriptGeneration || "", turnId);
    if (key && skipped) {
      rememberBounded(userSuppressedReplyKeys, key);
    } else if (key) {
      rememberBounded(archivedAudibleStarted, key);
      rememberBounded(archivedAudibleCompleted, key);
      queuedArchivedReplyKeys.delete(key);
      notifyHiddenLandingWaiters();
    }
  }
  void drainOwedArchivedReplies();
});

async function drainOwedArchivedReplies() {
  if (drainingArchivedReplies || !speakerOverride || isHardLocked()) return;
  if (userSpeaking || window.VoiceDock?.isLatched?.() || nativeGesture !== null || captureActive) return;
  if (window.Companion?.isPlayingArchived?.() || window.Companion?.hasActiveLiveSpeaking?.()) return;
  drainingArchivedReplies = true;
  try {
    while (owedArchivedReplyQueue.length > 0) {
      if (!speakerOverride || isHardLocked() || userSpeaking || window.VoiceDock?.isLatched?.()
        || nativeGesture !== null || captureActive
        || window.Companion?.isPlayingArchived?.() || window.Companion?.hasActiveLiveSpeaking?.()) break;
      const item = owedArchivedReplyQueue[0];
      if (item.sessionId !== openSessionId || userSuppressedReplyKeys.has(item.key)
        || liveAudibleCompleted.has(item.key) || archivedAudibleCompleted.has(item.key)
        || currentlyPlayingArchivedKey === item.key) {
        owedArchivedReplyQueue.shift();
        queuedArchivedReplyKeys.delete(item.key);
        continue;
      }
      if (liveReplySoundingForTurn(item.sessionId, Number(item.turnId))) break;
      const bubble = messageForTurn(item.sessionId, item.turnId);
      if (!bubble?.dataset.audioUrl) break;
      // Peek until playback starts audibly so blocked autoplay keeps the item queued for retry.
      const started = await (
        window.Companion?.playMessage?.(bubble, { autoAdvanceEnabled: false })
        ?? Promise.resolve(false)
      );
      if (!started || !window.Companion?.isPlayingArchivedAudibly?.(bubble)) break;
      if (owedArchivedReplyQueue[0] === item) owedArchivedReplyQueue.shift();
      queuedArchivedReplyKeys.delete(item.key);
      currentlyPlayingArchivedKey = item.key;
      rememberBounded(archivedAudibleStarted, item.key);
      notifyHiddenLandingWaiters();
      if (document.hidden) window.TherapyAccountGate?.noteBackgroundActivity?.();
      break;
    }
  } finally {
    drainingArchivedReplies = false;
  }
}

async function acknowledgeHiddenLandingIfAudible(landing, askedOn, viewGeneration, reading) {
  const noteOutOfView = () => {
    if (!landingAckSuperseded(landing, askedOn, viewGeneration)
        && landingsAwaitingView.has(landing.landingId)) {
      noteLanding(landing, "out of view");
    }
  };
  if (isHardLocked() || !speakerOverride || !landing.assistantTurnIds.length) {
    noteOutOfView();
    return;
  }
  // Single shared deadline anchored to landing receipt (inside T_SHOW_S = 3 s).
  const landingDeadline = (landing.receivedAtMs ?? performance.now()) + 2400;
  // 1) Try verified live audible start (covers streamed & buffered WebRTC downlink).
  const liveBudget = Math.min(1400, Math.max(0, landingDeadline - performance.now()));
  const liveAudible = liveBudget > 0
    ? await verifyHiddenLiveAudibleStart(
        landing.sessionId, landing.assistantTurnIds, askedOn, viewGeneration, liveBudget,
      )
    : false;
  if (liveAudible) {
    if (isHardLocked() || !speakerOverride || livePlayoutInaudible()) {
      noteOutOfView();
      return;
    }
    if (!landingsAwaitingView.delete(landing.landingId)) return;
    if (landingAckSuperseded(landing, askedOn, viewGeneration)) return;
    askedOn.send(JSON.stringify({ type: "answer_shown", landing_id: landing.landingId }));
    noteLanding(landing, "heard-hidden-live");
    return;
  }
  // 2) If not playing live and owned by this page (e.g. cross_slot / post-reconnect),
  //    route every un-heard turn through the single ordered archived playback queue.
  if (!landingIsOwedByThisPage(landing) || userSpeaking || window.VoiceDock?.isLatched?.()
    || nativeGesture !== null || captureActive) {
    noteOutOfView();
    return;
  }
  if (landingAckSuperseded(landing, askedOn, viewGeneration)) return;
  const missingAudio = landing.assistantTurnIds.some((tid) => !messageForTurn(landing.sessionId, tid)?.dataset.audioUrl);
  if (missingAudio) {
    const readBudget = Math.max(0, landingDeadline - performance.now());
    if (readBudget <= 0) {
      noteOutOfView();
      return;
    }
    let readTimer;
    await Promise.race([
      reading ?? readLanding(landing, askedOn, viewGeneration),
      new Promise((resolve) => { readTimer = setTimeout(resolve, readBudget); }),
    ]);
    clearTimeout(readTimer);
    if (landingAckSuperseded(landing, askedOn, viewGeneration)) return;
  }
  if (isHardLocked() || !speakerOverride || userSpeaking || window.VoiceDock?.isLatched?.()
    || nativeGesture !== null || captureActive) {
    noteOutOfView();
    return;
  }
  const gen = activeTranscriptGeneration || "";
  const allHaveAudioOrHeard = landing.assistantTurnIds.every((tid) =>
    turnHeardAudibly(landing.sessionId, gen, tid)
    || Boolean(messageForTurn(landing.sessionId, tid)?.dataset.audioUrl),
  );
  if (!allHaveAudioOrHeard) {
    noteOutOfView();
    return;
  }
  for (const tid of landing.assistantTurnIds) {
    enqueueOwedArchivedReply(landing.sessionId, tid, gen);
  }
  const alreadyAllHeard = landing.assistantTurnIds.every((tid) => turnHeardAudibly(landing.sessionId, gen, tid));
  let heardAll = alreadyAllHeard;
  const archiveBudget = Math.max(0, landingDeadline - performance.now());
  if (!heardAll && archiveBudget > 0) {
    const waiterPromise = new Promise((resolve) => {
      pendingHiddenLandingWaiters.set(landing.landingId, { landing, askedOn, viewGeneration, resolve });
    });
    void drainOwedArchivedReplies();
    let timer;
    heardAll = await Promise.race([
      waiterPromise,
      new Promise((resolve) => { timer = setTimeout(() => resolve(false), archiveBudget); }),
    ]);
    clearTimeout(timer);
    pendingHiddenLandingWaiters.delete(landing.landingId);
  }
  if (!heardAll || isHardLocked() || !speakerOverride) {
    noteOutOfView();
    return;
  }
  if (!landingsAwaitingView.delete(landing.landingId)) return;
  if (landingAckSuperseded(landing, askedOn, viewGeneration)) return;
  askedOn.send(JSON.stringify({ type: "answer_shown", landing_id: landing.landingId }));
  noteLanding(landing, "heard-hidden-archived");
}

function sendUserSpeaking(active, reason, press = userSpeaking, sampleOffset = null) {
  if (!press || !isActiveChannel()) return;
  if (active) press.peer = channel;
  press.seq += 1;
  channel.send(JSON.stringify({
    type: "user_speaking", active, turn_id: press.turnId, seq: press.seq, reason,
    ...(press.captureMode === "manual" ? {capture_mode: "manual"} : {}),
    ...(Number.isSafeInteger(sampleOffset) && sampleOffset >= 0 ? {sample_offset: sampleOffset} : {}),
    client_heard_ms: liveReplyStartedAt === null ? 0 : Math.round(performance.now() - liveReplyStartedAt),
  }));
}

// The press has ended, but its recording may still be draining or switching to HTTP.
function renewManualHandoff(press) {
  const {turnId, peer, owner} = press;
  const until = performance.now() + MANUAL_HANDOFF_LIMIT_MS;
  const current = () => isActiveChannel(peer) && owner === conversationOwnershipToken;
  const timer = setInterval(() => {
    const entry = audioTurnOutbox.get(turnId);
    if (!current() || userSpeaking || performance.now() >= until
      || !(nativeRows.has(turnId) || waitingAudioTurnBubbles.has(turnId) || entry && !entry.undelivered)) {
      clearInterval(timer);
      return;
    }
    sendUserSpeaking(false, "sending", press);
  }, USER_SPEAKING_HEARTBEAT_MS);
  const row = nativeRows.get(turnId);
  if (row) row.cancelHandoff = () => {
    clearInterval(timer);
    if (current()) sendUserSpeaking(false, "cancelled", press);
  };
}

function userSpeakingBegan(turnId, captureMode = "hands_free") {
  if (typeof suppressActiveLiveRepliesByUser === "function") suppressActiveLiveRepliesByUser();
  interruptLivePlayout();
  window.Companion?.stopPlayback?.();
  if (userSpeaking?.turnId === turnId) return;
  userSpeakingEnded(userSpeaking?.turnId, "cancelled");
  userSpeaking = {
    turnId, captureMode, seq: 0, peer: channel, owner: conversationOwnershipToken,
    timer: setInterval(() => sendUserSpeaking(true, "heartbeat"), USER_SPEAKING_HEARTBEAT_MS),
  };
  sendUserSpeaking(true, "onset");
  // A reply still awaited is superseded, not failed: what it waited for goes on.
  cancelTtfaWait();
  if (liveReplyStartedAt !== null) {
    silencingTurnId = userSpeaking.turnId;
    applySpeaker();
    clearInterval(replyDuckRamp);
    replyDuckRamp = null;
    botAudio.volume = 1.0;
  }
}

function userSpeakingEnded(turnId, reason) {
  if (!userSpeaking || userSpeaking.turnId !== turnId) {
    if (reason === "cancelled" && silencingTurnId === turnId) restoreReplyAfterHandsFree();
    return;
  }
  clearInterval(userSpeaking.timer);
  sendUserSpeaking(false, reason);
  const manual = userSpeaking.captureMode === "manual";
  if (manual && reason === "endpoint" && userSpeaking.peer) renewManualHandoff(userSpeaking);
  userSpeaking = null;
  if (!manual || reason !== "endpoint") restoreReplyAfterHandsFree();
  if ((!manual || reason === "cancelled") && typeof drainOwedArchivedReplies === "function") {
    void drainOwedArchivedReplies();
  }
  for (const [noticeTurnId, show] of voiceNoticesDeferred) {
    voiceNoticesDeferred.delete(noticeTurnId);
    const notice = durableVoiceNotices.get(noticeTurnId);
    if (!notice || notice.shown) continue;
    clearTimeout(notice.timer);
    notice.timer = setTimeout(show, VOICE_PROCESSING_NOTICE_MS);
  }
}

function restoreReplyAfterHandsFree() {
  if (silencingTurnId === null) return;
  silencingTurnId = null;
  applySpeaker();
}

function noteLivePresence(state) {
  if (state !== "speaking") {
    liveReplyStartedAt = null;
    return;
  }
  if (liveReplyStartedAt !== null) return;
  liveReplyStartedAt = performance.now();
  if (userSpeaking?.captureMode === "manual") {
    silencingTurnId = userSpeaking.turnId;
    applySpeaker();
  } else {
    restoreReplyAfterHandsFree();
  }
}

function validIceConfig(config) {
  // Everything below goes straight into a TURN url and the peer's credentials,
  // and the browser judges those at construction — past the retry this fetch is
  // given, so a config that answered badly would take the whole attempt down
  // under some other name. Judge it here instead, where a complaint still means
  // "ask again", and say which field was missing so a misconfigured relay is
  // one console line rather than an afternoon.
  const missing = [];
  const port = config?.port;
  if (!Number.isInteger(port) || port < 1 || port > 65535) missing.push("port");
  if (typeof config?.username !== "string" || !config.username) missing.push("username");
  if (typeof config?.credential !== "string" || !config.credential) {
    missing.push("credential");
  }
  if (missing.length) {
    throw new Error(`ICE config incomplete (${missing.join(", ")})`);
  }
  return config;
}

// The ICE (TURN) config is static for the page's lifetime — the server returns
// env-derived credentials with no expiry or rotation (see `ice_config()`), so a
// fetch at boot is valid for every connect that follows. Fetching it inside the
// gated connect segment made the first conversation's `create -> negotiate`
// span pay a network round trip that competes with every other warm pipeline in
// the same shared server (AC-1 co-load inflation). Cache the resolved config at
// the page lifetime so connect fetches nothing; refresh on failure only.
let _iceServersCache = null;
let _iceServersPrewarm = null;

async function fetchIceConfig(signal) {
  // One bounded fetch, its own timeout, the parent attempt's abort carried
  // through so a superseded connection stops waiting on it.
  const controller = new AbortController();
  const abort = () => controller.abort();
  signal.addEventListener("abort", abort, { once: true });
  let timedOut = false;
  const timer = setTimeout(() => { timedOut = true; abort(); }, 5000);
  try {
    const response = await fetch("/api/ice-config", {
      signal: controller.signal,
      priority: "high",
    });
    if (!response.ok) throw new Error(`ICE config failed (${response.status})`);
    return validIceConfig(await response.json());
  } catch (error) {
    // Our OWN timeout aborts the fetch too, but a config the network never
    // answered is a failure to reach the relay — not the supersession an
    // AbortError otherwise signals and the caller silently drops. Surface it as
    // a real error so the attempt is reported, recovered, and (if it keeps
    // failing) shown, rather than stalling the UI with nothing on screen.
    if (timedOut) throw new Error("ICE config timed out");
    throw error;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", abort);
  }
}

// Kick the config fetch at boot. Decoupled from any connect so the round trip
// happens while the owner is still looking at the empty transcript, never
// inside a budgeted segment. Safe to call repeatedly: the first call wins.
// Build the RTCIceServer array the peer constructor expects from the server's
// raw config. Shared by the boot prewarm and the in-connect retry loop so both
// cache the identical shape — a prewarm that cached the raw config object would
// hand `new RTCPeerConnection` a `{host, port, ...}` instead of `[{urls, ...}]`.
function buildIceServers(cfg) {
  const relayHost = typeof cfg.host === "string" && cfg.host ? cfg.host : location.hostname;
  const endpoints =
    Array.isArray(cfg.endpoints) && cfg.endpoints.length
      ? cfg.endpoints
      : [{ host: relayHost, port: cfg.port }];
  const urls = [];
  for (const ep of endpoints) {
    const host = typeof ep.host === "string" && ep.host ? ep.host : relayHost;
    const port = typeof ep.port === "number" ? ep.port : cfg.port;
    urls.push(`turn:${host}:${port}?transport=udp`);
    urls.push(`turn:${host}:${port}?transport=tcp`);
  }
  return [{ urls, username: cfg.username, credential: cfg.credential }];
}

function prewarmIceServers() {
  if (_iceServersPrewarm) return;
  const controller = new AbortController();
  const settled = fetchIceConfig(controller.signal)
    .then((cfg) => {
      _iceServersCache = buildIceServers(cfg);
      return _iceServersCache;
    })
    .finally(() => {
      // Allow a later retry if this attempt failed; the cache stays null so
      // connect falls through to its own fetch.
      _iceServersPrewarm = null;
    });
  // Boot calls this for its side effect and awaits nothing, so a rejection here
  // has no handler and surfaces as an unhandled rejection -- which `ice_config`
  // produces routinely, answering 503 until the model prewarm finishes. Mark it
  // handled on a BRANCH and store the original: `iceServers` still awaits
  // `settled` and must keep seeing the rejection to fall through to its retry
  // loop, which a `.catch(() => null)` on the stored promise would swallow,
  // handing `new RTCPeerConnection` a null config instead.
  settled.catch(() => {});
  _iceServersPrewarm = settled;
}

async function iceServers(signal) {
  // Fast path: a boot-time prewarm already resolved the static config. This is
  // the normal case and removes the per-connect fetch from the gated segment
  // entirely, so co-loaded warm pipelines cannot inflate create -> negotiate.
  if (_iceServersCache) return _iceServersCache;
  // A prewarm is in flight (or never started): await it once rather than
  // spawning a second competing fetch.
  if (_iceServersPrewarm) {
    try {
      return await _iceServersPrewarm;
    } catch (_) {
      // Fall through to the retry loop below; the failed prewarm cleared itself.
    }
  }
  // The server advertises only a private host candidate a phone cannot reach,
  // so the client's TURN relay is the ONLY path to the pipeline — a missing
  // relay is not "continue direct", because direct cannot carry here. Try
  // three times, then fail the attempt rather than build a peer that can never
  // connect and post an offer that looks fine and never carries a word.
  let lastError = null;
  for (let attempt = 0; attempt < 3 && !signal.aborted; attempt += 1) {
    try {
      const cfg = await fetchIceConfig(signal);
      // The relay usually lives on whatever host served this page, so that is
      // still the assumption until the server overrides it (see `buildIceServers`).
      // A single relay's transient failure cannot be the only thing attempt 1 can
      // reach: ICE fans out across every advertised endpoint and uses whichever
      // yields a candidate, so the second coturn instance removes the SPOF that
      // AC-17/AC-10 forbid.
      const servers = buildIceServers(cfg);
      // Resolve the cache so a later connect in this page lifetime skips the
      // fetch even if the boot prewarm never ran (e.g. a connect the instant the
      // page loaded, before prewarm settled).
      _iceServersCache = servers;
      return servers;
    } catch (error) {
      if (signal.aborted) break;
      Reconnect.progress();
      lastError = error;
      console.warn(`[ICE relay configuration attempt ${attempt + 1} failed]`, error);
    }
  }
  if (signal.aborted) {
    throw new DOMException("Connection attempt superseded", "AbortError");
  }
  telemetry.enqueue({ name: "ice_state", outcome: "error" });
  throw lastError || new Error("ICE relay configuration unavailable");
}

function signalingOutcome(state) {
  if (state === "stable") return "connected";
  if (state === "closed") return "disconnected";
  if ([
    "have-local-offer", "have-remote-offer",
    "have-local-pranswer", "have-remote-pranswer",
  ].includes(state)) return "success";
  return "error";
}

function connectionOutcome(state) {
  if (["connected", "completed"].includes(state)) return "connected";
  if (state === "failed") return "failed";
  if (["disconnected", "closed"].includes(state)) return "disconnected";
  if (["new", "checking", "connecting"].includes(state)) return "success";
  return "error";
}

function getStatsState(connection) {
  let state = statsStates.get(connection);
  if (!state) {
    state = {
      timer: null,
      inFlight: null,
      finalSampled: false,
      previousBytes: null,
      previousAt: null,
      probeOutcomes: new Set(),
    };
    statsStates.set(connection, state);
  }
  return state;
}

function selectedCandidatePair(report) {
  let selectedPair = null;
  for (const stat of report.values()) {
    if (stat.type === "transport" && stat.selectedCandidatePairId) {
      selectedPair = report.get(stat.selectedCandidatePairId) || selectedPair;
    }
    if (
      !selectedPair && stat.type === "candidate-pair" &&
      (stat.selected || (stat.nominated && stat.state === "succeeded"))
    ) {
      selectedPair = stat;
    }
  }
  return selectedPair;
}

function transportProbeLabel(field, value, absent) {
  if (value === null || value === undefined) return absent;
  const values = TRANSPORT_PROBE_ENUMS[field];
  return values.has(value) && !["none", "other"].includes(value) ? value : "other";
}

function buildTransportProbe(report, direct, outcome) {
  let transport = null;
  for (const stat of report.values()) {
    if (stat.type !== "transport") continue;
    transport ||= stat;
    if (stat.selectedCandidatePairId) {
      transport = stat;
      break;
    }
  }
  const selectedPair = selectedCandidatePair(report);
  const localCandidate = selectedPair?.localCandidateId
    ? report.get(selectedPair.localCandidateId) : null;
  return {
    name: "transport_probe",
    outcome,
    ice_state: transportProbeLabel("ice_state", direct.iceState, "other"),
    dtls_state: transportProbeLabel("dtls_state", transport?.dtlsState, "none"),
    sctp_state: transportProbeLabel("sctp_state", direct.sctpState, "none"),
    data_channel_state: transportProbeLabel(
      "data_channel_state", direct.channelState, "none",
    ),
    local_candidate_type: transportProbeLabel(
      "local_candidate_type", localCandidate?.candidateType, "none",
    ),
    relay_protocol: transportProbeLabel(
      "relay_protocol", localCandidate?.relayProtocol, "none",
    ),
  };
}

function sampleTransportProbe(connection, dataChannel, outcome) {
  const state = getStatsState(connection);
  if (state.probeOutcomes.has(outcome)) return;
  state.probeOutcomes.add(outcome);
  const direct = {
    iceState: connection.iceConnectionState,
    sctpState: connection.sctp?.state,
    channelState: dataChannel?.readyState,
  };
  void (async () => {
    try {
      const report = await connection.getStats();
      telemetry.enqueue(buildTransportProbe(report, direct, outcome));
      void telemetry.flush();
    } catch {
      // Diagnostics are best-effort and never participate in recovery.
    }
  })();
}

function buildWebRtcSample(report, state) {
  const event = { name: "webrtc_sample", outcome: "success" };
  let bytesReceived = 0;
  let hasBytes = false;
  let concealedSamples = 0;
  let hasConcealedSamples = false;
  let packetsLost = 0;
  let packetsReceived = 0;
  let hasPackets = false;
  const selectedPair = selectedCandidatePair(report);
  let rtt = Number.isFinite(selectedPair?.currentRoundTripTime)
    ? selectedPair.currentRoundTripTime : null;
  let jitter = null;

  for (const stat of report.values()) {
    if (stat.type === "remote-inbound-rtp" && Number.isFinite(stat.currentRoundTripTime)) {
      rtt ??= stat.currentRoundTripTime;
    }
    if (stat.type !== "inbound-rtp") continue;
    if (stat.kind && stat.kind !== "audio") continue;
    if (stat.mediaType && stat.mediaType !== "audio") continue;
    if (Number.isFinite(stat.jitter)) jitter ??= stat.jitter;
    if (Number.isFinite(stat.bytesReceived)) {
      bytesReceived += stat.bytesReceived;
      hasBytes = true;
    }
    if (Number.isFinite(stat.concealedSamples)) {
      concealedSamples += stat.concealedSamples;
      hasConcealedSamples = true;
    }
    if (Number.isFinite(stat.packetsLost) && Number.isFinite(stat.packetsReceived)) {
      packetsLost += Math.max(0, stat.packetsLost);
      packetsReceived += Math.max(0, stat.packetsReceived);
      hasPackets = true;
    }
  }

  if (rtt !== null) event.rtt_ms = rtt * 1000;
  if (jitter !== null) event.jitter_ms = jitter * 1000;
  if (hasPackets && packetsLost + packetsReceived > 0) {
    event.packet_loss_ratio = Math.min(1, Math.max(0,
      packetsLost / (packetsLost + packetsReceived)));
  }
  if (hasConcealedSamples) {
    event.concealed_samples = Math.min(1000000000, Math.round(concealedSamples));
  }
  const sampledAt = performance.now();
  if (hasBytes && state.previousBytes !== null && state.previousAt !== null) {
    const bytesDelta = Math.min(
      10000000000,
      Math.max(0, Math.round(bytesReceived - state.previousBytes)),
    );
    const elapsedMs = sampledAt - state.previousAt;
    event.bytes_delta = bytesDelta;
    if (elapsedMs > 0) event.bitrate_kbps = bytesDelta * 8 / elapsedMs;
  }
  if (hasBytes) {
    state.previousBytes = bytesReceived;
    state.previousAt = sampledAt;
  }
  const localCandidate = selectedPair?.localCandidateId
    ? report.get(selectedPair.localCandidateId) : null;
  const candidateType = localCandidate?.candidateType;
  if (["relay", "host", "srflx"].includes(candidateType)) {
    event.candidate_type = candidateType;
  }
  // Candidate IDs are used only for this lookup; no network or media identifiers leave the page.
  return event;
}

function sampleWebRtcStats(connection) {
  const state = getStatsState(connection);
  if (state.inFlight) return state.inFlight;
  const request = (async () => {
    try {
      telemetry.enqueue(buildWebRtcSample(await connection.getStats(), state));
    } catch {
      telemetry.enqueue({ name: "webrtc_sample", outcome: "error" });
    }
  })();
  state.inFlight = request;
  void request.finally(() => {
    if (state.inFlight === request) state.inFlight = null;
  });
  return request;
}

function startStatsSampling(connection) {
  const state = getStatsState(connection);
  if (state.timer !== null) return;
  state.timer = setInterval(() => {
    if (connection.connectionState === "connected") void sampleWebRtcStats(connection);
  }, 12000);
}

function stopStatsSampling(connection, finalSample) {
  const state = getStatsState(connection);
  if (state.timer !== null) clearInterval(state.timer);
  state.timer = null;
  if (!finalSample || state.finalSampled) return;
  state.finalSampled = true;
  let finalRequest;
  if (state.inFlight) {
    finalRequest = state.inFlight.then(() => sampleWebRtcStats(connection));
  } else {
    finalRequest = sampleWebRtcStats(connection);
  }
  void finalRequest.then(() => telemetry.flush());
}

/* Move an attempt to its next stage, and remember when.
 *
 * The stage alone answers "where did it stop" and nothing else; how long each of
 * the earlier ones took says why. A new stage is also the attempt getting
 * somewhere, which is what keeps it from being replaced. */
function enterStage(attempt, stage) {
  Reconnect.progress();
  attempt.stage = stage;
  markStage(attempt, stage);
}

/* A mark inside a stage, for when the stage itself is too coarse to attribute
 * the time. It leaves a timestamp and nothing else: `attempt.stage` is what
 * classifies a failure (`RETRYABLE_CAUSES` keys off it), so a sub-step that
 * moved it would rename failures that have nothing to do with it. */
function markStage(attempt, mark) {
  attempt.timeline?.push({
    stage: mark,
    at: Math.round(performance.now() - attempt.startedAt),
  });
}

/* A timeline is only readable against a healthy one. Printed on the abandoned
 * attempt alone it says "the microphone took seven seconds" with nothing to say
 * whether that is this host's normal cost or the defect being hunted, so a
 * connect that succeeds reports its own. */
function formatTimeline(attempt) {
  return (attempt.timeline || [])
    .map((entry) => `${entry.stage}@${entry.at}ms`)
    .join(" ");
}

function cancelConnectionAttempt() {
  const attempt = connectionAttempt;
  if (!attempt) return;
  connectionAttempt = null;
  // The timeline rides on this line rather than its own, because the two are
  // only useful together: "superseded at offer_request" is a fact about one
  // instant, and the stages before it are what make that instant explicable.
  const spent = formatTimeline(attempt);
  console.info(
    `[connection attempt ${attempt.id} superseded at ${attempt.stage || "unknown"}]`
    + (spent ? ` stages: ${spent}` : ""),
  );
  attempt.controller.abort();
}

function disconnectConversation(
  cancelPending = true,
  // Only the hidden-page flush asks for this: every other caller hangs up
  // through its own path, and a second POST is a second hang-up.
  {
    conversationEnded = false, releaseStandby = false, notifyServer = false, resumeMicrophone = false,
    cutParked = true, keepMicrophone = false,
  } = {},
) {
  if (cancelPending) cancelConnectionAttempt();
  if (conversationEnded && cutParked) captureRuntime?.cutoffParked();
  const connection = pc;
  const peerId = peerConnectionId;
  // Released first, so a turn still stopping is on the wire and named below.
  if (conversationEnded) {
    revokeVoiceInput();
    if (!resumeMicrophone) {
      voiceMicrophoneEnabled = false;
      voiceCaptureWasLive = false;
    }
    releaseVoiceCaptureForEndedConversation({ releaseStandby });
  }
  if (peerId && notifyServer) {
    const query = new URLSearchParams({ pc_id: peerId, client_id: offerClientId, ended: false });
    for (const turnId of unacknowledgedCompletedTurnIds()) {
      query.append("pending_turn", turnId);
    }
    void fetch(`/api/voice/disconnect?${query}`, {
      method: "POST",
      keepalive: true,
    }).catch(() => {});
  }
  pc = null;
  setPeerConnection(null);
  stopCandidatePosts(connection);
  if (connection) intentionalConnections.add(connection);
  // The peer cannot tell me whether it is being replaced or whether its
  // conversation is truly over; that decision belongs to the caller, and only an
  // ended one released capture above. A reconnect must keep the capture graph
  // alive so `setupAudioCapture` can swap in its new source without throwing
  // away the turn the owner is still holding.
  releaseTurnHold(); // while the channel can still carry it
  if (conversationEnded) userSpeakingEnded(userSpeaking?.turnId, "lifecycle");
  liveReplyStartedAt = null;
  clearLivePlayoutTracking();
  clearTransientLiveSpeaking();
  restoreReplyAfterHandsFree();
  if (channel) {
    clearAudioTurnAckDeadlinesForChannel(channel);
    channel.close();
  }
  captureRuntime?.setPeer(null);
  activeChannel = null;
  channel = null;
  renderKeptPublications();
  turnHoldActive = false; // a fresh peer never inherits a hold
  // Nor a turn it never carried, unless a released turn still waits for a channel.
  if (!hasNativeReleasedTurn()) Turn.reset();
  micSender = null;
  micSenderRoute = null;
  if (!keepMicrophone) {
    if (micTrack) micTrack.stop();
    micTrack = null;
    stopMicLevel();
  }
  if (connection) {
    stopStatsSampling(connection, true);
    if (!disconnectedConnections.has(connection)) {
      disconnectedConnections.add(connection);
      telemetry.enqueue({ name: "disconnect", outcome: "success" });
    }
    connection.close();
  }
  botAudio.srcObject = null;
  stopListeningForBotAudio();
  // The portrait follows the transcript, not the peer: tearing a connection
  // down to retry it leaves the conversation on screen, so it stays collapsed.
  // Ending for real clears the transcript, and that is what raises it again.
  Transport.reset(); // a conversation the owner ended is not an outage
  return peerId;
}

/* --- How long after I let go did I actually hear something ----------------
 *
 * The server measures this too, and it cannot measure it honestly: its stamp
 * lands three processors and a whole transport before the peer, so it excludes
 * the relay, the jitter buffer and playback. It is a lower bound on the wait,
 * never the wait. This is the same interval measured by the one party that did
 * the waiting.
 *
 * Off the reply's audio, not off the data-channel message that announces it.
 * Those two travel different paths — the announcement can arrive while the
 * audio is still in the jitter buffer — and the gap between them is exactly the
 * part the server already cannot see, so measuring the announcement would
 * reproduce the blind spot this exists to fill.
 *
 * A timer rather than `requestAnimationFrame`: rAF stops entirely in a
 * backgrounded tab, which would turn "the owner backgrounded the app" into
 * "the reply never arrived". A throttled timer loses resolution there instead,
 * and losing resolution is recoverable.
 */
const TTFA_SILENCE_FLOOR = 0.01; // RMS of a track carrying nothing but itself
const TTFA_POLL_MS = 20;
// The point where the client stops watching and files the turn as unanswered.
// Deliberately NOT named a budget: the other `*_BUDGET_MS` in this file and in
// `reconnect.js` are deadlines with teeth -- when they run out the app retries,
// or tells the owner the turn failed. This one has no consequence at all. It
// changes nothing on screen, gives up on nothing, and only decides when the
// measurement stops.
//
// So the number is a censoring bound, not a target. Every wait longer than it
// is excluded from the histogram, which means a *small* value here is the
// dangerous one: at 10 s the visible p99 could never exceed 10 s and the slow
// replies worth finding would be the exact ones deleted. Well past the worst
// server-side TTFA seen in the field (23.5 s), because a wait that long is the
// finding rather than an error. Bounded at all only so a page left open
// overnight is not still watching for a turn from yesterday.
//
// What counts as an acceptable wait is a threshold on this histogram's
// percentiles, decided elsewhere. It is not this constant.
const TTFA_STOP_LISTENING_AFTER_MS = 120000;
let ttfaContext = null;
let ttfaAnalyser = null;
let ttfaSamples = null;
let ttfaStartedAt = null;
let ttfaTimer = null;

// Attached when the reply's track arrives, which is once per connection and
// never per turn: building an audio graph on the answer path would put work in
// the one place this whole measurement exists to keep quick.
function listenForBotAudio(stream) {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  // Validate before tearing anything down. A second `ontrack` carrying no
  // stream is legal — a renegotiation that re-offers the audio m-line can
  // produce one — and releasing the working analyser first would leave this
  // connection with none at all. Nothing would then ever sound audible, so
  // every remaining turn would poll for the full cutoff and report a timeout
  // for a reply the owner actually heard.
  if (!AudioContextClass || !stream) return;
  stopListeningForBotAudio();
  try {
    const context = new AudioContextClass();
    const analyser = context.createAnalyser();
    analyser.fftSize = 512;
    // No smoothing: smoothing is for a meter someone looks at, and it would
    // drag the first sample of speech down towards the silence that preceded
    // it — which is the one sample this has to catch.
    analyser.smoothingTimeConstant = 0;
    context.createMediaStreamSource(stream).connect(analyser);
    ttfaContext = context;
    ttfaAnalyser = analyser;
    ttfaSamples = new Float32Array(analyser.fftSize);
    void context.resume().catch(() => { /* measured when it resumes, or not */ });
  } catch {
    // A browser that will not give us an audio graph reports no TTFA at all.
    // A number that is wrong about the owner's experience is worse than a gap.
    stopListeningForBotAudio();
  }
}

function stopListeningForBotAudio() {
  const context = ttfaContext;
  ttfaContext = null;
  ttfaAnalyser = null;
  ttfaSamples = null;
  if (context) void context.close().catch(() => { /* already gone */ });
}

function botAudioIsAudible() {
  if (!ttfaAnalyser || !ttfaSamples) return false;
  ttfaAnalyser.getFloatTimeDomainData(ttfaSamples);
  let squares = 0;
  for (const value of ttfaSamples) squares += value * value;
  return Math.sqrt(squares / ttfaSamples.length) > TTFA_SILENCE_FLOOR;
}

function startTtfaWait() {
  // Deliberately started even with no analyser yet. A turn spoken before the
  // peer finished connecting has a longer wait, not an absent one, and
  // dropping those would leave the histogram describing only the good days.
  abandonTtfaWait();
  ttfaStartedAt = performance.now();
  ttfaTimer = setTimeout(pollTtfa, TTFA_POLL_MS);
}

// Ends a wait that the reply never ended: the turn failed, the owner abandoned
// it, or a new turn replaced one still outstanding.
//
// This used to be `cancelTtfaWait` alone, and the silence was the bug. With
// only `success` and `timeout` ever reported, the two of them summed to the
// turns that survived long enough to be measured -- so a release that broke
// every second turn outright would move neither count, and the answered rate
// computed from them would not shift by a percentage point. The population
// being excluded was precisely the one worth alerting on.
//
// So it settles like the other two, with an outcome of its own and no
// duration. No duration because nothing was heard and there is nothing to
// time; the count is the entire value of the event, and it is what makes the
// three outcomes add up to the turns that were actually spoken.
function abandonTtfaWait() {
  if (ttfaStartedAt === null) return;
  settleTtfa("failed", null);
}

function cancelTtfaWait() {
  if (ttfaTimer !== null) clearTimeout(ttfaTimer);
  ttfaTimer = null;
  ttfaStartedAt = null;
}

function pollTtfa() {
  ttfaTimer = null;
  if (ttfaStartedAt === null) return;
  const waited = performance.now() - ttfaStartedAt;
  // The cutoff is tested FIRST, and the order is the whole point of having one.
  // Timers drift and coalesce, so over the ~6,000 polls of a full wait one of
  // them lands past the cutoff; if that poll also heard audio, checking
  // audibility first would record a duration the cutoff exists to exclude. The
  // bound has to hold on every sample or it is not a bound, and a histogram
  // whose censoring is "usually" applied cannot be read as censored at all.
  if (waited >= TTFA_STOP_LISTENING_AFTER_MS) return settleTtfa("timeout", null);
  if (botAudioIsAudible()) return settleTtfa("success", waited);
  ttfaTimer = setTimeout(pollTtfa, TTFA_POLL_MS);
}

function settleTtfa(outcome, waited) {
  cancelTtfaWait();
  const event = { name: "client_ttfa", outcome };
  // Only `success` carries a duration. A wait that ran out or was cut short by
  // the turn dying has nothing to report but the fact that it happened, and
  // recording the cutoff as though it were a measurement would mean the
  // histogram improves every time the app fails outright, which is the exact
  // way a latency SLI lies.
  //
  // The clamp is to the schema's own ceiling, not to anything expected here:
  // `pollTtfa` tests the cutoff before audibility, so a duration that reaches
  // this line is already below it. It stops a clock that jumped -- a suspended
  // tab resuming, a system time change -- from turning into a 422 that would
  // discard the whole batch, this event along with the rest of it.
  if (waited !== null) event.duration_ms = Math.min(600000, waited);
  telemetry.enqueue(event);
}

// One subscription instead of an edit at each of the eight places a turn
// changes hands. Only a released recording starts the clock: `CAPTURED` is what
// separates it from a typed turn, which reaches `SENDING` directly and is a
// different wait with a different shape — mixing the two in one unlabelled
// histogram would describe neither.
Turn.subscribe((state, reason, previous) => {
  if (state === Turn.STATES.SENDING && previous === Turn.STATES.CAPTURED) {
    startTtfaWait();
    return;
  }
  // A turn that failed or was abandoned ends the wait without ending it well:
  // nothing was heard and nothing is coming, so it is reported as such rather
  // than dropped. `COMPLETE` is deliberately absent: it is the reply's *text*,
  // which can land before the first sound of it does.
  if (state === Turn.STATES.FAILED || state === Turn.STATES.IDLE) {
    abandonTtfaWait();
  }
});

function startMicLevel(stream) {
  stopMicLevel();
  if (!window.VoiceDock) return;
  // Reads the capture producer's own level: the worklet graph's analyser, or the
  // track-processor worker's RMS. A context of its own, opened as the owner
  // starts speaking, glitched every live sink (see `captureIsQuiet`). Only when
  // the capture graph could not be built does the meter open its own.
  let fallback = null;
  let samples = null;
  let hiddenTimer = null;
  let active = true;
  const scheduleNext = () => {
    if (!active) return;
    if (document.hidden) {
      micLevelFrame = null;
      if (hiddenTimer === null) hiddenTimer = setTimeout(sample, 50);
    } else {
      if (hiddenTimer !== null) {
        clearTimeout(hiddenTimer);
        hiddenTimer = null;
      }
      micLevelFrame = requestAnimationFrame(sample);
    }
  };
  const onVisibility = () => {
    if (!active) return;
    if (document.hidden) {
      if (micLevelFrame !== null) {
        cancelAnimationFrame(micLevelFrame);
        micLevelFrame = null;
      }
      if (hiddenTimer === null) hiddenTimer = setTimeout(sample, 50);
    } else {
      if (hiddenTimer !== null) {
        clearTimeout(hiddenTimer);
        hiddenTimer = null;
      }
      if (micLevelFrame === null) micLevelFrame = requestAnimationFrame(sample);
    }
  };
  const sample = () => {
    hiddenTimer = null;
    if (!active) return;
    let analyser = captureMeter;
    if (!analyser && captureUnavailable && fallback !== false) {
      // `false` remembers a refusal so a failing context is not retried per frame.
      fallback ??= openFallbackMeter(stream) ?? false;
      analyser = fallback ? fallback.analyser : null;
    }
    let level = ledgerCapture(captureGraph) ? captureGraph.level : 0;
    if (analyser) {
      if (samples?.length !== analyser.fftSize) samples = new Float32Array(analyser.fftSize);
      analyser.getFloatTimeDomainData(samples);
      let squares = 0;
      for (const value of samples) squares += value * value;
      level = Math.sqrt(squares / samples.length);
    }
    VoiceDock.setMicLevel(level);
    window.Companion?.setMicLevel(level);
    scheduleNext();
  };
  document.addEventListener("visibilitychange", onVisibility);
  micLevelStop = () => {
    active = false;
    document.removeEventListener("visibilitychange", onVisibility);
    if (hiddenTimer !== null) {
      clearTimeout(hiddenTimer);
      hiddenTimer = null;
    }
    if (fallback) void fallback.context.close().catch((error) => {
      console.warn("[microphone meter cleanup failed]", error);
    });
  };
  scheduleNext();
}

function openFallbackMeter(stream) {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) return null;
  try {
    const context = new AudioContextClass();
    const analyser = context.createAnalyser();
    analyser.fftSize = 512;
    analyser.smoothingTimeConstant = 0.8;
    context.createMediaStreamSource(stream).connect(analyser);
    void context.resume().catch((error) => {
      console.warn("[microphone meter resume failed]", error);
    });
    return { context, analyser };
  } catch (error) {
    console.warn("[microphone meter unavailable]", error);
    return null;
  }
}

function stopMicLevel() {
  if (micLevelFrame !== null) cancelAnimationFrame(micLevelFrame);
  micLevelFrame = null;
  const stop = micLevelStop;
  micLevelStop = null;
  stop?.();
  window.VoiceDock?.setMicLevel(0);
  window.Companion?.setMicLevel(0);
}

// --- Reliable voice-turn capture ------------------------------------------
//
// A voice turn is not trusted to the live media path. That path only
// carries once the peer is connected — up to ~4 s into a cold start — and drops
// whatever a hostile network loses along the way, which is how a long message
// arrived as its last two words. Instead the whole utterance is captured here
// as PCM16 and sent over the data channel, which is ordered and reliable: it
// does not depend on the connection being up the instant a word is spoken, nor
// on every media packet surviving.
let heldTurnActive = false; // a press-and-hold turn is being buffered right now
let bufferedTurnMode = null; // the dock mode owning the current reliable turn
let captureContext = null; // worklet producer's 16 kHz AudioContext, otherwise null
let captureNode = null; // worklet producer's AudioWorkletNode, otherwise null
let captureGraph = null; // the active capture producer (worklet or track processor)
let captureStandbyGraph = null; // source-free graph for the next conversation
let captureGraphPromise = null; // in-flight standby preparation
let captureGraphGeneration = 0; // invalidates preparation across page lifecycle
let captureActiveGraphRecoveryPending = false;
// The microphone track the last activated graph could not take.
let captureRefusedTrack = null;
let captureStandbyGraphRecoveryPending = false;
let unmatchedCaptureGraphFailures = 0; // failures reported, each owed one recovery report
let captureSource = null; // the active producer's microphone source, replaceable on reconnect
let captureNodeConnected = false; // active node already pulls through destination
let captureSourceLease = 0; // prevents a superseded stream from attaching late
let capturedChunks = []; // Int16Array batches for the turn being captured
let captureActive = false; // the worklet is recording
let captureRequested = false; // a turn began before the worklet was ready
let audioTurnAdmissionReserved = false; // one admitted turn awaiting its outbox row
let pendingVoiceAdmission = null; // gesture waiting for durable recovery to load
let captureArmRequested = false; // pointer-down arrived before graph preparation
let pushCaptureOwned = false; // blocks RTP attachment until a press-owned stop is done
let failedVoiceGesturePending = false; // its release must preserve not_recorded
let failedCaptureRecoveryTurn = null; // cancel can still discard its parked draft
let captureCancelled = false; // the gesture was abandoned; send no audio
let captureTurnPolicyLease = -1; // ownership revision that opened the active turn
let captureUnavailable = false; // the worklet failed; only hands-free may fall back live
let captureStreamMode = "idle"; // routes worklet frames to pre-roll or the turn
let captureMeter = null; // level-meter analyser on the worklet producer's own context
let captureRun = null; // the producer run the current gesture records into
let captureRunSequence = 0;
let captureRunPressOwned = false; // the current run was started for a push-to-talk press
let audioTurnHeldMessages = null; // the current turn's messages, held behind an older `end`
let standbyPreparationPending = false; // next graph waits for capture to go quiet
let handsFreePreRoll = [];
let handsFreePreRollSamples = 0;
let audioTurnPartialTimer = null;
let audioTurnSeq = 0; // orders the audio_turn messages of one turn
const queuedAudioTurns = []; // audio_turn messages awaiting an open channel
let audioTurnId = null; // the id the current turn is captured, held, and acked under

/* Stopped runs still owed their `done`, oldest first.
 *
 * A stop is answered once the producer has placed it, which on the track
 * processor is the release plus its margin plus however far its worker lags. A
 * new gesture does not wait for that: it opens its own run at once, and the
 * stopped one keeps its own state here until its `done`. A turn record is
 * `{kind: "turn", turnId, seq, chunks, cancelled, run, pressOwned, stopAt,
 * watchdog, reopenLive, heldMessages, done}`; its `done` puts it on the wire. A
 * pre-roll record is `{kind: "pre-roll", run, pressOwned, stopAt, watchdog,
 * done}`; its audio is dropped, as nothing is sent for a touch that never became
 * a turn. A draft record (`{kind: "draft", turnId, chunks, run, ...}`) is a turn
 * a hang-up froze: kept as an unsent draft, never sent. Records leave in the
 * order they stopped, and a stop the producer never answers completes at its
 * watchdog.
 */
let stoppingTurns = [];
let stopsAnsweredWaiters = []; // hang-ups waiting for every owed stop
let captureTeardownDeferred = false; // a failed attempt's teardown, held for a stop

// The current turn, in the shape of a stopping record, over the globals the
// rest of the page knows it by.
const currentAudioTurn = {
  get turnId() { return audioTurnId; },
  get seq() { return audioTurnSeq; },
  set seq(value) { audioTurnSeq = value; },
  get chunks() { return capturedChunks; },
  set chunks(value) { capturedChunks = value; },
  get cancelled() { return captureCancelled; },
  set cancelled(value) { captureCancelled = value; },
  get heldMessages() { return audioTurnHeldMessages; },
  set heldMessages(value) { audioTurnHeldMessages = value; },
};

function newestStoppingTurn() {
  return stoppingTurns.findLast((record) => record.kind === "turn") ?? null;
}

// The mic re-attaches only once the turn that asked for it is on the wire.
function liveReopenPending() {
  return stoppingTurns.some((record) => record.kind === "turn" && record.reopenLive);
}

/* Two producers feed `handleCaptureMessage` one protocol: Int16Array batches of
 * PCM16 at 16 kHz, then `{done: true}` after a stop's last batch.
 *
 * On Chromium a MediaStreamTrackProcessor, read in `mic-capture-worker.js`,
 * captures from a ten-second queue. The WebAudio capture sink holds about one
 * buffer, so a stalled audio thread there drops audio or pads it with zeros.
 * Elsewhere, and for the rest of the page once the track-processor path has
 * failed, the AudioWorklet graph (`mic-capture-worklet.js`) captures.
 *
 * `window.__therapyCaptureBackend = "worklet"`, set before load by test init
 * scripts only, pins the worklet for tests about that mechanism; it is read
 * once, here. `window.__therapyCaptureKind` reports the producer, read-only.
 */
let captureWorkletPinned = window.__therapyCaptureBackend === "worklet";
let captureWorkletAutoPinned = false;

function trackProcessorUnavailable() {
  if (captureWorkletPinned) return "pinned";
  if (typeof globalThis.MediaStreamTrackProcessor !== "function") return "missing_mstp";
  if (typeof globalThis.MediaStreamTrackGenerator !== "function") return "missing_generator";
  if (typeof globalThis.AudioData !== "function") return "missing_audio_data";
  if (typeof globalThis.Worker !== "function") return "missing_worker";
  if (!globalThis.AudioContext || !globalThis.AudioWorkletNode
    || !("audioWorklet" in AudioContext.prototype)) return "missing_worklet";
  return null;
}

function trackProcessorCaptureSupported() {
  return trackProcessorUnavailable() === null;
}

function reportCaptureBackend(graph, outcome, reason, packet) {
  const track = graph?.source?.track ?? micTrack;
  const event = {
    name:"audio_capture_backend", outcome,
    capture_producer: packet?.producer ?? (graph?.kind === "worklet" ? "render" : "native-marked"),
    capture_ua_ch: Array.isArray(navigator.userAgentData?.brands) ? "present" : "missing",
    track_rate_hz:track?.getSettings?.().sampleRate ?? packet?.inputRate ?? null,
    context_rate_hz:graph?.ledger?.renderContext?.sampleRate ?? packet?.rate ?? null,
    ...(reason ? {capture_reason:reason} : {}),
  };
  performance.mark("capture.backend", {detail:event});
  telemetry.enqueue(event);
}
Object.defineProperty(window, "__therapyCaptureKind", {
  enumerable: false,
  get: () => (captureGraph || captureStandbyGraph)?.kind
    ?? (trackProcessorCaptureSupported() ? "mstp" : "worklet"),
});
// Turns put on the wire but not yet confirmed durably stored by the server,
// keyed by turn id. A turn stays here until its audio_turn_ack arrives, so a
// drop before that ack cannot lose it: the next channel to open resends every
// turn still here — whole, under the same id — and the server stores each once
// (it dedupes by turn id). An entry leaves only when the server confirms it, or
// when the owner abandons the gesture that would have sent it.
const audioTurnOutbox = new Map();
// Durable acceptance releases PCM but not message identity. These lightweight
// entries live only until the transcript or post-acceptance outcome arrives.
const pendingDurableAudioTurns = new Map();
// Every turn the server has said it holds, for this page's lifetime: a device
// copy restored later is a second copy, whatever the transcript shows by then.
const serverHeldAudioTurns = new Set();
// The first render's wall clock of each turn the server accepted and nobody has
// seen resolved yet, kept with the outbox once the recording is let go: how long its
// owner has waited outlives the PCM, a reload included (Sol review of 613a662, #5).
const acceptedAudioTurnFirstRenders = new Map();
// When a message still without a connection says so in its words (Debug notices).
const AUDIO_TURN_DELIVERY_BUDGET_MS = 15000;
/* How long a sent turn waits for the server to confirm it, before going again.
 *
 * It runs on an open channel that has already carried the turn. Below it sits the
 * server's own no-progress backstop (`_TURN_NO_PROGRESS_S`, 8s): the server speaks
 * for a turn nothing is happening to, and it should get to do that before the phone
 * spends the recording again. After the first, each wait is AUDIO_TURN_RETRY_MS.
 */
const AUDIO_TURN_ACK_DEADLINE_MS = 10000;
const AUDIO_TURN_RETRY_MS = 20000;
/* How long a message waits on its channel before the app takes another way with it:
 * sends it again, or with no channel posts it (`needsVoiceUpload`). Armed by the
 * thing that draws the waiting bubble, `ensurePendingAudioTurnBubble`, so no
 * delivery path can leave one waiting with nothing behind it.
 *
 * What the owner reads meanwhile is dots. Words and a button come only when the app
 * gives up on it (`Reconnect.gaveUp`); while the connection itself is being repaired
 * they are the banner's to say, never the message's.
 */
const AUDIO_TURN_PENDING_RESOLUTION_BUDGET_MS = 25000;
const VOICE_PROCESSING_NOTICE_MS = 6000;
const DURABLE_VOICE_STATUS_TIMEOUT_MS = 4000;
const DURABLE_VOICE_RECONCILE_INTERVAL_MS = 2000;
const DURABLE_VOICE_RECONCILE_MAX_MS = 15000;

/* A message's clock is the turn's, not any one path's (spec C2 R33.3).
 *
 * It starts when the turn's pending state is first drawn, and nothing that happens
 * to the turn afterwards starts it again: not its acceptance, not a reconnect that
 * resends it, not the server's recovery of it, not a repaint on coming back.
 * Only the owner asking again starts a new one: a retry is a new promise.
 */
function pendingAgeMs(pendingSince) {
  return pendingSince == null ? 0 : Math.max(0, performance.now() - pendingSince);
}

/* The page's clock does not survive a reload, so the first render is kept on the
 * wall clock too, with the turn's outbox record: a turn restored after a reload
 * keeps the promise it made when first drawn (C3 Part 3b), never a fresh one. */
function startPendingClock(entry) {
  if (entry.pendingSinceWallMs != null) return;
  // The wait may have started on a bubble drawn before this entry existed.
  entry.pendingSince ??= performance.now();
  entry.pendingSinceWallMs = Math.round(Date.now() - (performance.now() - entry.pendingSince));
  if (entry.ledger) void captureRecoveryStore.setPublicationFirstRender(
    entry.turnId, entry.sessionId, entry.pendingSinceWallMs,
  );
}

function pendingSinceFromWall(wallMs) {
  if (!Number.isFinite(wallMs)) return null;
  return performance.now() - Math.max(0, Date.now() - wallMs);
}
const AUDIO_TURN_RATE = 16000;
const AUDIO_TURN_CHUNK_SAMPLES = 6000; // ~0.375 s -> ~16 KB of base64 a message
// I keep the syllable spoken before hands-free can declare my turn.
const AUDIO_TURN_PRE_ROLL_SAMPLES = Math.round(AUDIO_TURN_RATE * 0.4);
const AUDIO_TURN_OUTBOX_DB = "therapy-voice-outbox";

/* The worklet's source is fetched once per page before the source-free graph is
 * prepared below. A cold fetch here previously sat in the HARD-gated
 * create->offer segment (measured 1542ms of a 1629ms budget breach). The module
 * is on the service-worker shell cache already; warming it here also gives page
 * setup the earliest possible start. */
let workletSourcePromise = null;
function warmWorkletSource() {
  if (workletSourcePromise === null) {
    workletSourcePromise = fetch("/mic-capture-worklet.js")
      .then((response) => {
        if (!response.ok) throw new Error(`worklet source failed (${response.status})`);
        return response.text();
      });
  }
  return workletSourcePromise;
}
warmWorkletSource();
const AUDIO_TURN_OUTBOX_DB_VERSION = 3;
const AUDIO_TURN_OUTBOX_STORE = "turns";
// When each accepted turn was first drawn, from its ACK to its visible resolution:
// `{ turn_id, first_render_wall_ms, hands_free }`, no audio. Pruned with the outbox's day.
const AUDIO_TURN_FIRST_RENDER_STORE = "first_renders";
// The named durable draft store, and the only place audio I never finished is
// kept. Deliberately not the outbox beside it: the outbox is for turns awaiting
// delivery, and a partial has nothing for a round trip to complete — the server
// cannot ack an utterance I have not finished, so any upload of one would be the
// auto-commit this refuses. A record leaves here when I ask for it to be sent,
// when the turn it belongs to is completed and stored, or when it goes stale.
// The keyspace has been called `partials` since it was created and a rename
// needs a version upgrade, which would strand every draft already written; a
// draft *is* a persisted partial, so the two words mean one thing here.
const AUDIO_TURN_DRAFT_STORE = "partials";
const PROTECTED_AUDIO_DRAFT_DB = "therapy-voice-protected-drafts";
const PROTECTED_AUDIO_DRAFT_STORE = "recordings";
// I risk at most two seconds of speech so I work the device less while talking.
const AUDIO_TURN_PARTIAL_PERSIST_INTERVAL_MS = 2000;
// Automatic replay is a crash bridge, not a voice archive: one day and eight
// turns bound it. Past that a recording waits, unsent, for its owner to resend or
// discard it (spec Decisions 2026-10-10) — never deleted for age or count.
const AUDIO_TURN_OUTBOX_MAX_TURNS = 8;
const AUDIO_TURN_OUTBOX_MAX_AGE_MS = 24 * 60 * 60 * 1000;
// Admission, rather than eviction, bounds recordings whose delivery is unresolved.
const AUDIO_TURN_UNRESOLVED_MAX_TURNS = 16;
const AUDIO_TURN_COMPLETED_RECOVERY_KIND = "completed";
// A draft is worth offering to send only while it still belongs to the
// conversation it was spoken into. An hour covers a call, a commute, an
// errand — the interruptions that background a page mid-sentence — and past it
// half a thought dropped into a conversation that has moved on says something
// the owner never meant. So a stale draft stays visible as unsent and stops
// offering to go. Retention stays the outbox's own bound above: the record
// itself is pruned at a day, so nothing accumulates.
const AUDIO_TURN_DRAFT_MAX_AGE_MS = 60 * 60 * 1000;
const AUDIO_TURN_STORAGE_TIMEOUT_MS = 3000;
const audioTurnStorageOperations = new Map();

function warnAudioTurnStorage(error) {
  console.warn("[voice-turn recovery unavailable]", error);
}

function openAudioTurnStorage(onLateOpen = null, {
  name = AUDIO_TURN_OUTBOX_DB,
  version = AUDIO_TURN_OUTBOX_DB_VERSION,
  stores = [AUDIO_TURN_OUTBOX_STORE, AUDIO_TURN_DRAFT_STORE, AUDIO_TURN_FIRST_RENDER_STORE],
} = {}) {
  return new Promise((resolve) => {
    let request;
    let settled = false;
    let timedOut = false;
    let timer = null;
    const finish = (database) => {
      if (settled) return false;
      settled = true;
      if (timer !== null) clearTimeout(timer);
      resolve(database);
      return true;
    };
    if (!window.indexedDB) {
      warnAudioTurnStorage(new Error("IndexedDB is unavailable"));
      finish(null);
      return;
    }
    try {
      request = window.indexedDB.open(name, version);
    } catch (error) {
      warnAudioTurnStorage(error);
      finish(null);
      return;
    }
    timer = setTimeout(() => {
      warnAudioTurnStorage(new Error("IndexedDB open timed out"));
      timedOut = finish(null);
    }, AUDIO_TURN_STORAGE_TIMEOUT_MS);
    request.onupgradeneeded = () => {
      try {
        const database = request.result;
        for (const store of stores) {
          if (!database.objectStoreNames.contains(store)) {
            database.createObjectStore(store, { keyPath: "turn_id" });
          }
        }
      } catch (error) {
        warnAudioTurnStorage(error);
        try { request.transaction?.abort(); } catch {}
        finish(null);
      }
    };
    request.onerror = () => {
      warnAudioTurnStorage(request.error || new Error("IndexedDB open failed"));
      finish(null);
    };
    request.onblocked = () => {
      warnAudioTurnStorage(new Error("IndexedDB open was blocked"));
      finish(null);
    };
    request.onsuccess = () => {
      const database = request.result;
      const adopted = finish(database) || (timedOut && onLateOpen !== null);
      if (!adopted) {
        database.close();
        return;
      }
      database.onversionchange = () => database.close();
      if (timedOut) onLateOpen(database);
    };
  });
}

function openScopedAudioTurnStorage(onLateOpen, options = {}) {
  const ready = window.TherapyAccountGate?.accountReady;
  if (!ready) return openAudioTurnStorage(onLateOpen, options);
  return ready.then(accountId => openAudioTurnStorage(onLateOpen, accountId
    ? {...options, name: VoiceStorage.name(options.name ?? AUDIO_TURN_OUTBOX_DB, accountId)} : options));
}

let audioTurnStorageDatabase = openScopedAudioTurnStorage(adoptLateAudioTurnStorage);
// A separate database lets already-open legacy tabs keep writing without pruning these drafts.
let protectedAudioDraftDatabase = openScopedAudioTurnStorage((database) => {
  protectedAudioDraftDatabase = Promise.resolve(database);
  audioTurnOutboxHydration = hydrateAudioTurnOutbox();
}, { name: PROTECTED_AUDIO_DRAFT_DB, version: 1, stores: [PROTECTED_AUDIO_DRAFT_STORE] });

// A store that opens after the bounded wait was slow, not broken: take it, so
// what the owner says from here on is protected again and they are told so.
function adoptLateAudioTurnStorage(database) {
  const unprotected = [...audioTurnOutbox.keys()];
  audioTurnStorageDatabase = Promise.resolve(database);
  audioTurnOutboxHydration = hydrateAudioTurnOutbox();
  void audioTurnOutboxHydration.then((hydrated) => {
    if (!hydrated) return;
    void captureRuntime?.adoptLegacy(knownLegacyPublications(true)).then(flushQueuedAudioTurns);
    for (const turnId of unprotected) persistAudioTurn(turnId);
    ensureAudioTurnAdmissionNotice();
  });
}

function runAudioTurnStorageTransaction(database, storeNames, mode, start) {
  return new Promise((resolve, reject) => {
    let transaction;
    try {
      transaction = database.transaction(storeNames, mode);
    } catch (error) {
      reject(error);
      return;
    }
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      try { transaction.abort(); } catch {}
      reject(new Error("IndexedDB transaction timed out"));
    }, AUDIO_TURN_STORAGE_TIMEOUT_MS);
    const finish = (error = null) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (error) reject(error);
      else resolve();
    };
    transaction.oncomplete = () => finish();
    transaction.onabort = () => finish(
      transaction.error || new Error("IndexedDB transaction aborted"),
    );
    transaction.onerror = () => finish(
      transaction.error || new Error("IndexedDB transaction failed"),
    );
    try {
      start(transaction);
    } catch (error) {
      try { transaction.abort(); } catch {}
      finish(error);
    }
  });
}

function queueAudioTurnStorage(turnId, operation, storage = audioTurnStorageDatabase) {
  const previous = audioTurnStorageOperations.get(turnId) || Promise.resolve();
  const next = previous.then(async () => {
    const database = await storage;
    if (!database) return false;
    await operation(database);
    return true;
  }).catch((error) => {
    warnAudioTurnStorage(error);
    return false;
  });
  audioTurnStorageOperations.set(turnId, next);
  void next.then(() => {
    if (audioTurnStorageOperations.get(turnId) === next) {
      audioTurnStorageOperations.delete(turnId);
    }
  });
  return next;
}

function isPersistedAudioTurn(record) {
  if (
    !record
    || typeof record !== "object"
    || typeof record.turn_id !== "string"
    || !record.turn_id
    || record.turn_id.length > 256
    || !Number.isFinite(record.created_at)
    || !Number.isFinite(record.created_order)
    || (record.pending_since != null && !Number.isFinite(record.pending_since))
    || !Array.isArray(record.messages)
    || record.messages.length < 2
  ) return false;
  if (
    record.ownership_token != null
    && (typeof record.ownership_token !== "string"
      || !record.ownership_token
      || record.ownership_token.length > 256)
  ) return false;
  if (
    record.session_id != null
    && (typeof record.session_id !== "string"
      || !record.session_id
      || record.session_id.length > 64)
  ) return false;
  return record.messages.every((message, index) => {
    if (
      !message
      || typeof message !== "object"
      || message.type !== "audio_turn"
      || message.turn_id !== record.turn_id
      || message.seq !== index
      || message.rate !== AUDIO_TURN_RATE
    ) return false;
    if (index === 0) return message.phase === "begin";
    if (index === record.messages.length - 1) return message.phase === "end";
    return message.phase === "chunk"
      && typeof message.pcm === "string"
      && message.pcm.length > 0;
  });
}

function retainedPersistedAudioTurns(records, liveManualAttempts = new Set()) {
  const oldest = Date.now() - AUDIO_TURN_OUTBOX_MAX_AGE_MS;
  const automatic = records
    .filter((record) => (
      isPersistedAudioTurn(record)
      && record.manual_only !== true
      && record.created_at >= oldest
    ))
    .sort((left, right) => (
      left.created_at - right.created_at
      || left.created_order - right.created_order
    ))
    .slice(-AUDIO_TURN_OUTBOX_MAX_TURNS);
  const manual = records.filter((record) => (
    isPersistedAudioTurn(record)
    && record.manual_only === true
    && liveManualAttempts.has(record.turn_id)
  ));
  return [...automatic, ...manual];
}

function completedAudioTurnRecoveryRecord(record) {
  return { ...record, recovery_kind: AUDIO_TURN_COMPLETED_RECOVERY_KIND };
}

function isPersistedCompletedAudioTurnRecovery(record) {
  return record?.recovery_kind === AUDIO_TURN_COMPLETED_RECOVERY_KIND
    && isPersistedAudioTurn(record);
}

function migrateExcludedPersistedAudioTurns(turnStore, draftStore, records, retained) {
  const keep = new Set(retained.map((record) => record.turn_id));
  const migrated = [];
  for (const record of records) {
    if (keep.has(record?.turn_id)) continue;
    if (isPersistedAudioTurn(record)) {
      const recovery = completedAudioTurnRecoveryRecord(record);
      draftStore.put(recovery);
      migrated.push(recovery);
    }
    if (typeof record?.turn_id === "string") turnStore.delete(record.turn_id);
  }
  return migrated;
}

function concatenatePcmChunks(chunks) {
  let total = 0;
  for (const chunk of chunks) total += chunk.length;
  const pcm = new Int16Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    pcm.set(chunk, offset);
    offset += chunk.length;
  }
  return pcm;
}

function completeAudioTurnMessages(turnId, pcm, sessionId = null) {
  let seq = 0;
  const begin = {
    type: "audio_turn",
    phase: "begin",
    seq: seq++,
    rate: AUDIO_TURN_RATE,
    turn_id: turnId,
    live: false,
  };
  if (typeof sessionId === "string" && sessionId) begin.session_id = sessionId;
  const messages = [begin];
  for (let i = 0; i < pcm.length; i += AUDIO_TURN_CHUNK_SAMPLES) {
    const window = pcm.subarray(
      i,
      Math.min(i + AUDIO_TURN_CHUNK_SAMPLES, pcm.length),
    );
    messages.push({
      type: "audio_turn",
      phase: "chunk",
      seq: seq++,
      rate: AUDIO_TURN_RATE,
      pcm: pcmToBase64(window),
      turn_id: turnId,
    });
  }
  messages.push({
    type: "audio_turn",
    phase: "end",
    seq,
    rate: AUDIO_TURN_RATE,
    turn_id: turnId,
  });
  return messages;
}

function persistedAudioTurnPartialPcm(record) {
  if (record?.pcm instanceof Int16Array) return record.pcm;
  if (
    record?.pcm instanceof ArrayBuffer
    && record.pcm.byteLength > 0
    && record.pcm.byteLength % Int16Array.BYTES_PER_ELEMENT === 0
  ) return new Int16Array(record.pcm);
  return null;
}

function isPersistedAudioTurnPartial(record) {
  return Boolean(
    record
    && typeof record === "object"
    && typeof record.turn_id === "string"
    && record.turn_id
    && record.turn_id.length <= 256
    && Number.isFinite(record.createdAt)
    && record.rate === AUDIO_TURN_RATE
    && (record.ownership_token == null
      || (typeof record.ownership_token === "string"
        && record.ownership_token.length > 0
        && record.ownership_token.length <= 256))
    && (record.session_id == null
      || (typeof record.session_id === "string"
        && record.session_id.length > 0
        && record.session_id.length <= 64))
    && persistedAudioTurnPartialPcm(record)?.length,
  );
}

function retainedPersistedAudioTurnPartials(records) {
  const oldest = Date.now() - AUDIO_TURN_OUTBOX_MAX_AGE_MS;
  const partials = records.filter(isPersistedAudioTurnPartial);
  const recent = partials
    .filter((record) => (
      record.capture_unconfirmed !== true && record.createdAt >= oldest
    ))
    .sort((left, right) => (
      left.createdAt - right.createdAt
      || left.turn_id.localeCompare(right.turn_id)
    ))
    .slice(-AUDIO_TURN_OUTBOX_MAX_TURNS);
  return [...recent, ...partials.filter(record => record.capture_unconfirmed === true)];
}

function prunePersistedAudioTurnPartials(store, records, retained) {
  const keep = new Set(retained.map((record) => record.turn_id));
  for (const record of records) {
    if (
      keep.has(record?.turn_id)
      || isPersistedCompletedAudioTurnRecovery(record)
    ) continue;
    if (typeof record?.turn_id === "string") store.delete(record.turn_id);
  }
}

function writeAudioTurnDraft(record) {
  if (record.capture_unconfirmed === true) {
    return queueAudioTurnStorage(record.turn_id, (database) => (
      runAudioTurnStorageTransaction(database, PROTECTED_AUDIO_DRAFT_STORE, "readwrite",
        (transaction) => transaction.objectStore(PROTECTED_AUDIO_DRAFT_STORE).put(record))
    ), protectedAudioDraftDatabase);
  }
  return queueAudioTurnStorage(record.turn_id, (database) => (
    runAudioTurnStorageTransaction(
      database,
      AUDIO_TURN_DRAFT_STORE,
      "readwrite",
      (transaction) => {
        const store = transaction.objectStore(AUDIO_TURN_DRAFT_STORE);
        store.put(record);
        const request = store.getAll();
        request.onsuccess = () => {
          const retained = retainedPersistedAudioTurnPartials(request.result);
          prunePersistedAudioTurnPartials(store, request.result, retained);
        };
      },
    )
  ));
}

// The running draft of the sentence being spoken, rewritten every couple of
// seconds. It is what survives a device that freezes an app mid-word — an
// incoming call, a killed tab — with no chance to flush anything.
function persistCapturedAudioTurnPartial(turnId) {
  const entry = audioTurnOutbox.get(turnId);
  if (!entry || audioTurnId !== turnId || !captureActive) {
    return Promise.resolve();
  }
  const pcm = concatenatePcmChunks(capturedChunks);
  if (!pcm.length) return Promise.resolve();
  return writeAudioTurnDraft({
    turn_id: turnId,
    createdAt: entry.createdAt,
    rate: AUDIO_TURN_RATE,
    ownership_token: entry.ownershipToken,
    session_id: entry.sessionId,
    pcm,
  });
}

function scheduleAudioTurnPartialPersistence(turnId) {
  if (audioTurnPartialTimer !== null) clearTimeout(audioTurnPartialTimer);
  audioTurnPartialTimer = setTimeout(async () => {
    audioTurnPartialTimer = null;
    if (!captureActive || audioTurnId !== turnId) return;
    await persistCapturedAudioTurnPartial(turnId);
    if (captureActive && audioTurnId === turnId) {
      scheduleAudioTurnPartialPersistence(turnId);
    }
  }, AUDIO_TURN_PARTIAL_PERSIST_INTERVAL_MS);
}

function stopAudioTurnPartialPersistence() {
  if (audioTurnPartialTimer !== null) clearTimeout(audioTurnPartialTimer);
  audioTurnPartialTimer = null;
}

/* Words I recorded and nobody sent.
 *
 * Keyed by turn id, each with the bubble that says so. The map, not the bubble,
 * is what holds a draft: a transcript rebuilt from the server drops every
 * element that was never history, and this is where the ones that were not are
 * drawn again from. Loaded from the draft store at launch, so a reload shows the
 * same drafts rather than losing them or quietly sending them.
 */
const unsentAudioTurnDrafts = new Map();
let audioTurnStorageFullBubble = null;
let audioTurnRecoveryUnavailableBubble = null;
let audioTurnCaptureFailedBubble = null;
let audioTurnNoSoundBubble = null;
let audioTurnPressStillHeldBubble = null;

function isStaleUnsentAudioTurnDraft(record) {
  if (record.nativePublication || record.capture_unconfirmed === true || isPersistedCompletedAudioTurnRecovery(record)) return false;
  return Date.now() - record.createdAt > AUDIO_TURN_DRAFT_MAX_AGE_MS;
}

function rememberUnsentAudioTurnDraft(record) {
  unsentAudioTurnDrafts.get(record.turn_id)?.bubble?.remove();
  unsentAudioTurnDrafts.set(record.turn_id, { record, bubble: null });
  ensureUnsentAudioTurnDraftBubbles();
}

function forgetUnsentAudioTurnDraft(turnId) {
  const draft = unsentAudioTurnDrafts.get(turnId);
  if (!draft) return null;
  unsentAudioTurnDrafts.delete(turnId);
  draft.bubble?.remove();
  draft.bubble = null;
  return draft.record;
}

function unresolvedAudioTurnCount() {
  return new Set([
    ...audioTurnOutbox.keys(),
    ...unsentAudioTurnDrafts.keys(),
    ...nativeRows.keys(),
    ...(captureRecoveryStore?.items().flatMap(({record}) => record.ids) ?? []),
  ]).size;
}

function audioTurnStorageLow() {
  return VoiceStorage.full(VoiceStorage.bytes(audioTurnOutbox, unsentAudioTurnDrafts) + (captureRecoveryStore?.audioBytes ?? 0));
}

function audioTurnStorageFull(reserved = 0) {
  return unresolvedAudioTurnCount() + reserved >= AUDIO_TURN_UNRESOLVED_MAX_TURNS || audioTurnStorageLow();
}

function clearAudioTurnStorageFullNotice() {
  if (audioTurnStorageFull()) return;
  audioTurnStorageFullBubble?.remove();
  audioTurnStorageFullBubble = null;
}

function showAudioTurnStorageFullNotice() {
  const low = audioTurnStorageLow();
  if (low) {
    if (!audioTurnStorageFullBubble?.isConnected) VoiceStorage.trim();
    void VoiceStorage.refresh().then(clearAudioTurnStorageFullNotice);
  }
  if (audioTurnStorageFullBubble?.isConnected) return;
  audioTurnStorageFullBubble = addMessage(
    "user",
    I18n.t(low ? "voiceStorageLow" : "voiceStorageFull"),
    null,
  );
  audioTurnStorageFullBubble.dataset.voiceStorageFull = "true";
}

function showAudioTurnRecoveryUnavailableNotice() {
  if (audioTurnRecoveryUnavailableBubble?.isConnected) return;
  audioTurnRecoveryUnavailableBubble = addMessage(
    "user",
    I18n.t("voiceRecoveryUnavailable"),
    null,
  );
  audioTurnRecoveryUnavailableBubble.dataset.voiceRecoveryUnavailable = "true";
}

/* Debug notices (the "…" menu, off by default; `?debug=1` turns them on for one page load).
 * Off, a voice turn in flight shows dots and a notice the user cannot act on is a cue on the
 * mic; their words stay for screen readers. On, every word shows, for dogfooding and bug reports. */
const VOICE_DEBUG_KEY = "voiceDebugNotices";
const VOICE_CUE_MS = 1600;
let voiceCueTimer = null;

function voiceDebugOn() {
  return document.documentElement.dataset.voiceDebug === "true";
}

function setVoiceDebugNotices(on, persist = true) {
  document.documentElement.dataset.voiceDebug = on ? "true" : "false";
  if (!persist) return;
  joinHandsFreeParts();
  try {
    localStorage.setItem(VOICE_DEBUG_KEY, on ? "on" : "off");
  } catch {}
}

{
  let stored = false;
  try {
    stored = localStorage.getItem(VOICE_DEBUG_KEY) === "on";
  } catch {}
  setVoiceDebugNotices(stored || new URLSearchParams(location.search).get("debug") === "1", false);
}

// The bubble stays in the chat for its lifecycle; Debug notices off, CSS hides it and this cues it.
function quietVoiceNotice(bubble) {
  bubble.dataset.voiceDiagnostic = "true";
  if (voiceDebugOn()) return;
  const status = $("voice-cue-status");
  if (status) status.textContent = bubble.textContent;
  const root = document.documentElement;
  delete root.dataset.voiceCue;
  void root.offsetWidth;
  root.dataset.voiceCue = "true";
  clearTimeout(voiceCueTimer);
  voiceCueTimer = setTimeout(() => {
    delete root.dataset.voiceCue;
    if (status) status.textContent = "";
  }, VOICE_CUE_MS);
}

const CAPTURE_FAILED_NOTICE_MS = 5000;
let audioTurnCaptureFailedTimer = null;

// One at a time, and it leaves: a failure already told is not kept in the conversation.
function showAudioTurnCaptureFailedNotice(key = "voiceCaptureFailed") {
  const text = I18n.t(key);
  clearTimeout(audioTurnCaptureFailedTimer);
  const shown = audioTurnCaptureFailedBubble?.isConnected
    && (key === "voiceCaptureFailed" || audioTurnCaptureFailedBubble.textContent === text);
  if (!shown) {
    audioTurnCaptureFailedBubble?.remove();
    audioTurnCaptureFailedBubble = addMessage(
      "user",
      text,
      null,
    );
    audioTurnCaptureFailedBubble.dataset.voiceCaptureFailed = key;
    audioTurnCaptureFailedBubble.setAttribute("role", "status");
  }
  const bubble = audioTurnCaptureFailedBubble;
  if (bubble.dataset.voiceCaptureFailed === "voiceCaptureFailed") quietVoiceNotice(bubble);
  audioTurnCaptureFailedTimer = setTimeout(() => {
    bubble.remove();
    if (audioTurnCaptureFailedBubble === bubble) audioTurnCaptureFailedBubble = null;
  }, CAPTURE_FAILED_NOTICE_MS);
}

// A press this short was a tap, not an attempt to speak: its silence is not news.
const NO_SOUND_BRIEF_PRESS_MS = 500;
const NO_SOUND_NOTICE_MS = 4000;
let audioTurnNoSoundTimer = null;

// One at a time: repeated silent presses replace it rather than pile up. It is not part of the conversation.
function showAudioTurnNoSoundNotice() {
  clearTimeout(audioTurnNoSoundTimer);
  audioTurnNoSoundBubble?.remove();
  const bubble = audioTurnNoSoundBubble = addMessage("user", I18n.t("voiceNoSound"), null);
  bubble.dataset.voiceNoSound = "true";
  bubble.setAttribute("role", "status");
  quietVoiceNotice(bubble);
  audioTurnNoSoundTimer = setTimeout(() => {
    bubble.remove();
    if (audioTurnNoSoundBubble === bubble) audioTurnNoSoundBubble = null;
  }, NO_SOUND_NOTICE_MS);
}

// One per refused press: each replaces the one before.
function showAudioTurnPressStillHeldNotice() {
  audioTurnPressStillHeldBubble?.remove();
  audioTurnPressStillHeldBubble = addMessage(
    "user",
    I18n.t("voicePressStillHeld"),
    null,
  );
  audioTurnPressStillHeldBubble.dataset.voiceStillFinishing = "true";
  quietVoiceNotice(audioTurnPressStillHeldBubble);
}

function ensureAudioTurnAdmissionNotice() {
  if (audioTurnOutboxHydrationState === "failed" && audioTurnStorageTold) {
    audioTurnStorageFullBubble?.remove();
    audioTurnStorageFullBubble = null;
    showAudioTurnRecoveryUnavailableNotice();
    return;
  }
  audioTurnRecoveryUnavailableBubble?.remove();
  audioTurnRecoveryUnavailableBubble = null;
  if (
    audioTurnStorageFull(Number(audioTurnAdmissionReserved))
  ) {
    showAudioTurnStorageFullNotice();
    return;
  }
  audioTurnStorageFullBubble?.remove();
  audioTurnStorageFullBubble = null;
}

async function discardUnsentAudioTurnDraft(turnId) {
  const draft = unsentAudioTurnDrafts.get(turnId);
  if (!draft || draft.discarding) return;
  draft.discarding = true;
  const bubble = draft.bubble;
  const discard = bubble?.querySelector("[data-voice-unsent-discard]");
  if (discard) discard.disabled = true;
  bubble?.setAttribute("data-voice-unsent-discard-pending", "true");
  bubble?.querySelector("[data-voice-unsent-discard-error]")?.remove();
  const protectedDraft = draft.record.capture_unconfirmed === true;
  const deleted = draft.record.nativeRecoveryDraft
    ? (captureRecoveryStore?.discard(turnId) ?? true)
    : draft.record.nativePublication
      ? await captureRuntime.discardPublication(turnId, draft.record.session_id)
      : await deletePersistedAudioTurn(turnId, null, { protectedDraft });
  if (deleted) {
    if (stagedRecordingSegments.has(turnId)) discardStagedSegments(turnId, draft.record.session_id);
    if (unsentAudioTurnDrafts.get(turnId) === draft) forgetUnsentAudioTurnDraft(turnId);
    clearAudioTurnStorageFullNotice();
    return;
  }
  if (unsentAudioTurnDrafts.get(turnId) !== draft) return;
  draft.discarding = false;
  bubble?.removeAttribute("data-voice-unsent-discard-pending");
  if (discard) discard.disabled = false;
  const error = document.createElement("p");
  error.dataset.voiceUnsentDiscardError = "true";
  error.textContent = I18n.t("voiceMessageUnsentDiscardFailed");
  bubble?.appendChild(error);
}

// Unsent, and said so plainly: not sending, not being thought about. Outlined
// like every other message that is not yet part of the conversation, and while
// it is still recent it carries the only thing that can put it on a wire — the
// owner deciding to. Past the staleness bound the offer goes and the note stays,
// because the alternative is replaying half a thought into a conversation that
// has moved on since.
function drawUnsentAudioTurnDraft(draft) {
  const stale = isStaleUnsentAudioTurnDraft(draft.record);
  const completed = draft.record.nativePublication || isPersistedCompletedAudioTurnRecovery(draft.record);
  const bubble = addMessage(
    "user",
    I18n.t(
      completed
        ? "voiceMessageDeliveryUnconfirmed"
        : (stale ? "voiceMessageUnsentStale"
          : (draft.record.capture_unconfirmed ? "voiceMessageCaptureUnconfirmed" : "voiceMessageUnsent")),
    ),
    null,
  );
  bubble.dataset.voiceUnsent = "true";
  if (stale) {
    bubble.dataset.voiceUnsentStale = "true";
  } else {
    const send = document.createElement("button");
    send.type = "button";
    send.className = "voice-unsent-send";
    send.dataset.voiceUnsentSend = draft.record.turn_id;
    send.textContent = I18n.t(draft.record.capture_unconfirmed
      ? "voiceMessageCaptureRetry" : "voiceMessageUnsentSend");
    send.addEventListener("click", () => {
      sendUnsentAudioTurnDraft(draft.record.turn_id);
    });
    bubble.appendChild(send);
  }
  const discard = document.createElement("button");
  discard.type = "button";
  discard.className = "voice-unsent-discard";
  discard.dataset.voiceUnsentDiscard = draft.record.turn_id;
  discard.textContent = I18n.t("voiceMessageUnsentDiscard");
  discard.addEventListener("click", () => {
    discardUnsentAudioTurnDraft(draft.record.turn_id);
  });
  bubble.appendChild(discard);
  return bubble;
}

function ensureUnsentAudioTurnDraftBubbles() {
  reconcileManualRecoveryDraftCards();
  for (const draft of unsentAudioTurnDrafts.values()) {
    // The outbox sends it by itself.
    if (draft.record.nativePublication) {
      draft.bubble?.remove();
      draft.bubble = null;
      continue;
    }
    if (draft.bubble?.isConnected) continue;
    draft.bubble = drawUnsentAudioTurnDraft(draft);
  }
}

/* The one way a preserved partial reaches the server: because I asked.
 *
 * From here it is an ordinary turn — framed begin to end under its own id,
 * held in the outbox until the server confirms it, and answered like anything
 * else I say. Which is why it is framed only now: a partial the app sent by
 * itself would be a sentence I never finished, answered as though I had.
 */
function sendUnsentAudioTurnDraft(turnId) {
  const draft = unsentAudioTurnDrafts.get(turnId);
  if (!draft || draft.discarding) return;
  if (draft.record.nativeRecoveryDraft) {
    const destination = draft.record.session_id || openSessionId;
    if (!destination) return;
    draft.discarding = true;
    void (async () => {
      try {
        const intent = await captureRecoveryStore?.prepareRetry?.(turnId, destination);
        if (!intent) {
          draft.discarding = false;
          return;
        }
        const outcome = await postKeptRecording({
          id: intent.turnId,
          session: intent.session,
          pcm: intent.pcm,
          persona: intent.persona,
          accountId: intent.accountId,
          onset: intent.onset,
          captureMode: intent.captureMode,
          ...(intent.segmentCount > 0 ? {segmentCount: intent.segmentCount} : {}),
        });
        if (outcome === "accepted") {
          captureRecoveryStore?.discard(turnId);
          forgetUnsentAudioTurnDraft(turnId);
          keptRecordingSettled({
            id: intent.turnId,
            session: intent.session,
            outcome: "accepted",
            captureMode: intent.captureMode,
          });
          return;
        }
      } catch { /* Leave draft on screen for retry. */ }
      draft.discarding = false;
    })();
    return;
  }
  if (draft.record.nativePublication) {
    const {session_id: session, ownership_token: owner, createdAt} = draft.record;
    if (session !== openSessionId) return;
    forgetUnsentAudioTurnDraft(turnId);
    applyCaptureEffect({type: "publication-ready", id: turnId, session, owner, createdAt, manualReplay: true});
    if (!captureRuntime.retry(turnId, true)) {
      discardAudioTurn(turnId, {persist: false});
      rememberUnsentAudioTurnDraft(draft.record);
    }
    return;
  }
  if (isPersistedCompletedAudioTurnRecovery(draft.record)) {
    sendCompletedAudioTurnRecovery(draft.record);
    return;
  }
  const pcm = persistedAudioTurnPartialPcm(draft.record);
  // Gone stale while it sat on screen. Redrawn rather than sent, so the offer
  // the owner just took is withdrawn where they can see it was.
  if (!pcm?.length || isStaleUnsentAudioTurnDraft(draft.record)) {
    draft.bubble?.remove();
    draft.bubble = null;
    ensureUnsentAudioTurnDraftBubbles();
    return;
  }
  const messages = completeAudioTurnMessages(turnId, pcm, draft.record.session_id ?? null);
  if (draft.record.capture_unconfirmed === true) {
    const attempt = {
      ...draft.record,
      created_at: Date.now(),
      created_order: performance.timeOrigin + performance.now(),
      messages,
    };
    queueManualAudioTurn(draft.record, attempt, { protectedDraft: true });
    return;
  }
  forgetUnsentAudioTurnDraft(turnId);
  // The draft row goes and the outbox row replaces it. Both writes are queued
  // under the same turn id, which runs them in this order.
  deletePersistedAudioTurn(turnId);
  audioTurnOutbox.set(turnId, {
    turnId,
    messages,
    ownershipToken: draft.record.ownership_token ?? conversationOwnershipToken,
    sessionId: draft.record.session_id ?? null,
    viewGeneration: conversationViewGeneration,
    pendingBubble: null,
    deliveryTimer: null,
    ackTimer: null,
    resolutionTimer: null,
    undelivered: false,
    ackChannel: null,
    // Sent now, so the outbox's own age bound runs from now: what it holds is a
    // turn awaiting delivery, and it has been awaiting it since this moment.
    createdAt: Date.now(),
    createdOrder: performance.timeOrigin + performance.now(),
  });
  queuedAudioTurns.push(...messages);
  holdPendingAudioTurn(turnId, !channel || channel.readyState !== "open");
  flushQueuedAudioTurns();
}

function persistedAudioTurnRecord(record) {
  const persisted = {
    turn_id: record.turn_id,
    created_at: record.created_at,
    created_order: record.created_order,
    messages: record.messages.map((message) => ({ ...message })),
  };
  if (typeof record.ownership_token === "string") {
    persisted.ownership_token = record.ownership_token;
  }
  if (typeof record.session_id === "string") {
    persisted.session_id = record.session_id;
  }
  if (record.manual_only === true) persisted.manual_only = true;
  return persisted;
}

function sendCompletedAudioTurnRecovery(record, attempt = record) {
  let promoted = false;
  void queueAudioTurnStorage(record.turn_id, async (database) => {
    await runAudioTurnStorageTransaction(
      database,
      [AUDIO_TURN_OUTBOX_STORE, AUDIO_TURN_DRAFT_STORE],
      "readwrite",
      (transaction) => {
        transaction.objectStore(AUDIO_TURN_OUTBOX_STORE).put(
          persistedAudioTurnRecord({
            ...attempt,
            manual_only: true,
          }),
        );
        transaction.objectStore(AUDIO_TURN_DRAFT_STORE).delete(record.turn_id);
      },
    );
    promoted = true;
  }).then(async () => {
    if (promoted || !await audioTurnStorageDatabase) queueManualAudioTurn(record, attempt);
  });
}

function queueManualAudioTurn(record, attempt, { protectedDraft = false } = {}) {
  if (unsentAudioTurnDrafts.get(record.turn_id)?.record !== record) return;
  forgetUnsentAudioTurnDraft(record.turn_id);
  const entry = {
    turnId: record.turn_id,
    messages: attempt.messages.map((message) => ({ ...message })),
    ownershipToken: record.ownership_token ?? null,
    sessionId: record.session_id ?? null,
    viewGeneration: conversationViewGeneration,
    pendingBubble: null,
    deliveryTimer: null,
    ackTimer: null,
    resolutionTimer: null,
    undelivered: false,
    ackChannel: null,
    createdAt: attempt.created_at,
    createdOrder: attempt.created_order,
    manualReplay: true,
    protectedDraft,
  };
  audioTurnOutbox.set(record.turn_id, entry);
  queuedAudioTurns.push(...entry.messages);
  holdPendingAudioTurn(record.turn_id, !channel || channel.readyState !== "open", {
    persist: false,
  });
  clearAudioTurnStorageFullNotice();
  flushQueuedAudioTurns();
}

function persistAudioTurn(turnId) {
  const entry = audioTurnOutbox.get(turnId);
  if (entry?.ledger) return;
  if (!entry || entry.protectedDraft || entry.messages.at(-1)?.phase !== "end") return;
  const record = {
    turn_id: turnId,
    created_at: entry.createdAt,
    created_order: entry.createdOrder,
    ownership_token: entry.ownershipToken,
    session_id: entry.sessionId,
    messages: entry.messages.map((message) => ({ ...message })),
  };
  if (Number.isFinite(entry.pendingSinceWallMs)) {
    record.pending_since = entry.pendingSinceWallMs;
  }
  if (entry.manualReplay === true) record.manual_only = true;
  let migrated = [];
  let committed = false;
  void queueAudioTurnStorage(turnId, async (database) => {
    await runAudioTurnStorageTransaction(
      database,
      [AUDIO_TURN_OUTBOX_STORE, AUDIO_TURN_DRAFT_STORE],
      "readwrite",
      (transaction) => {
        const store = transaction.objectStore(AUDIO_TURN_OUTBOX_STORE);
        const draftStore = transaction.objectStore(AUDIO_TURN_DRAFT_STORE);
        store.put(record);
        draftStore.delete(turnId);
        const request = store.getAll();
        request.onsuccess = () => {
          const liveManualAttempts = new Set(
            [...audioTurnOutbox.values()]
              .filter((candidate) => candidate.manualReplay === true)
              .map((candidate) => candidate.turnId),
          );
          const retained = retainedPersistedAudioTurns(
            request.result,
            liveManualAttempts,
          );
          migrated = migrateExcludedPersistedAudioTurns(
            store,
            draftStore,
            request.result,
            retained,
          );
        };
      },
    );
    committed = true;
  }).then(() => {
    if (!committed) return;
    for (const recovery of migrated) {
      if (
        audioTurnOutbox.has(recovery.turn_id)
        || unsentAudioTurnDrafts.has(recovery.turn_id)
      ) retireAudioTurnToRecovery(recovery);
    }
  });
}

/* Lets go of a turn's stored recording. Given its first render, keeps that in the
 * same transaction, so no moment holds neither: the server has the turn, and its
 * promise still has to be kept. */
function deletePersistedAudioTurn(turnId, firstRenderWallMs = null, { protectedDraft = false } = {}) {
  if (typeof turnId !== "string" || !turnId) return Promise.resolve(false);
  const keep = Number.isFinite(firstRenderWallMs);
  if (keep) acceptedAudioTurnFirstRenders.set(turnId, firstRenderWallMs);
  const legacy = queueAudioTurnStorage(turnId, (database) => (
    runAudioTurnStorageTransaction(
      database,
      keep
        ? [AUDIO_TURN_OUTBOX_STORE, AUDIO_TURN_DRAFT_STORE, AUDIO_TURN_FIRST_RENDER_STORE]
        : [AUDIO_TURN_OUTBOX_STORE, AUDIO_TURN_DRAFT_STORE],
      "readwrite",
      (transaction) => {
        transaction.objectStore(AUDIO_TURN_OUTBOX_STORE).delete(turnId);
        transaction.objectStore(AUDIO_TURN_DRAFT_STORE).delete(turnId);
        if (keep) {
          transaction.objectStore(AUDIO_TURN_FIRST_RENDER_STORE).put({
            turn_id: turnId,
            first_render_wall_ms: firstRenderWallMs,
            hands_free: handsFreeTurns.has(turnId),
          });
        }
      },
    )
  ));
  const protectedCopy = queueAudioTurnStorage(turnId, (database) => (
    runAudioTurnStorageTransaction(database, PROTECTED_AUDIO_DRAFT_STORE, "readwrite",
      transaction => transaction.objectStore(PROTECTED_AUDIO_DRAFT_STORE).delete(turnId))
  ), protectedAudioDraftDatabase);
  return Promise.all([legacy, protectedCopy]).then(async ([deletedLegacy, deletedProtected]) => {
    if (!protectedDraft) return deletedLegacy;
    return (deletedLegacy || !(await audioTurnStorageDatabase))
      && (deletedProtected || !(await protectedAudioDraftDatabase));
  });
}

/* The turn has resolved visibly (its words, or a terminal outcome, are drawn): its
 * promise is kept and its first render is not needed any more. */
function forgetAudioTurnFirstRender(turnId) {
  if (!acceptedAudioTurnFirstRenders.delete(turnId)) return;
  void queueAudioTurnStorage(turnId, (database) => (
    runAudioTurnStorageTransaction(
      database,
      [AUDIO_TURN_FIRST_RENDER_STORE],
      "readwrite",
      (transaction) => {
        transaction.objectStore(AUDIO_TURN_FIRST_RENDER_STORE).delete(turnId);
      },
    )
  ));
}

/* The earliest instant this page knows a turn was first drawn at, on its own clock:
 * its outbox entry's, or the one kept after its recording was let go. */
function firstRenderOf(turnId) {
  const drawn = audioTurnOutbox.get(turnId)?.pendingSince ?? null;
  const kept = pendingSinceFromWall(acceptedAudioTurnFirstRenders.get(turnId));
  if (drawn == null) return kept;
  return kept == null ? drawn : Math.min(drawn, kept);
}

/* A store that answered after history drew a turn from the server's age alone: the
 * turn takes its earlier first render now, and its deadline from it. */
function applyKeptAudioTurnFirstRenders() {
  for (const turnId of acceptedAudioTurnFirstRenders.keys()) {
    const kept = pendingSinceFromWall(acceptedAudioTurnFirstRenders.get(turnId));
    if (kept == null) continue;
    const notice = durableVoiceNotices.get(turnId);
    if (notice) watchDurableVoiceReply(turnId, notice.sessionId, kept);
    const pending = pendingDurableAudioTurns.get(turnId);
    if (!pending || pending.status || pending.pendingSince == null) continue;
    if (kept >= pending.pendingSince) continue;
    pending.pendingSince = kept;
    if (pending.statusTimer === null) continue;
    clearTimeout(pending.statusTimer);
    pending.statusTimer = null;
    scheduleDurableVoiceResolution(turnId, pending);
  }
}

/* What the last run of this page left behind, taken up in the two ways they
 * differ by.
 *
 * A stored turn is a whole utterance still owed to the server: it goes back into
 * the outbox and onto the next open channel, under the id it already had. A
 * stored draft is a sentence that was never finished, and it is not resent —
 * there is nothing for the server to complete, so it comes back as unsent and
 * waits for the owner. Promoting drafts into turns here used to be how a crash
 * was recovered, which meant a reload could answer half a thought as though it
 * were a whole one: the same auto-commit as backgrounding, arriving later.
 */
async function rehydrateAudioTurnOutbox() {
  const database = await audioTurnStorageDatabase;
  let retained = [];
  let drafts = [];
  let recoveries = [];
  let firstRenders = [];
  const protectedDatabase = await protectedAudioDraftDatabase;
  let protectedDrafts = [];
  if (protectedDatabase) {
    await runAudioTurnStorageTransaction(protectedDatabase, PROTECTED_AUDIO_DRAFT_STORE, "readonly", (transaction) => {
      const request = transaction.objectStore(PROTECTED_AUDIO_DRAFT_STORE).getAll();
      request.onsuccess = () => { protectedDrafts = request.result.filter(isPersistedAudioTurnPartial); };
    });
  }
  if (!database) {
    for (const record of protectedDrafts) rememberUnsentAudioTurnDraft(record);
    throw new Error("Voice recovery storage is unavailable");
  }
  await runAudioTurnStorageTransaction(
    database,
    [AUDIO_TURN_OUTBOX_STORE, AUDIO_TURN_DRAFT_STORE, AUDIO_TURN_FIRST_RENDER_STORE],
    "readwrite",
    (transaction) => {
      const turnStore = transaction.objectStore(AUDIO_TURN_OUTBOX_STORE);
      const draftStore = transaction.objectStore(AUDIO_TURN_DRAFT_STORE);
      const firstRenderStore = transaction.objectStore(AUDIO_TURN_FIRST_RENDER_STORE);
      const firstRenderRequest = firstRenderStore.getAll();
      firstRenderRequest.onsuccess = () => {
        const now = Date.now();
        for (const record of firstRenderRequest.result) {
          const kept = typeof record?.turn_id === "string"
            && Number.isFinite(record.first_render_wall_ms)
            && now - record.first_render_wall_ms <= AUDIO_TURN_OUTBOX_MAX_AGE_MS;
          if (kept) firstRenders.push(record);
          else if (typeof record?.turn_id === "string") {
            firstRenderStore.delete(record.turn_id);
          }
        }
      };
      const turnRequest = turnStore.getAll();
      const draftRequest = draftStore.getAll();
      let turnRecords = null;
      let draftRecords = null;
      const recover = () => {
        if (turnRecords === null || draftRecords === null) return;
        retained = retainedPersistedAudioTurns(turnRecords);
        const migrated = migrateExcludedPersistedAudioTurns(
          turnStore,
          draftStore,
          turnRecords,
          retained,
        );
        const storedRecoveries = draftRecords.filter(
          isPersistedCompletedAudioTurnRecovery,
        );
        recoveries = [...storedRecoveries, ...migrated];
        // A turn that reached the outbox store was completed, so its draft has
        // already served its purpose; the completed copy is the one to keep.
        const completed = new Set([
          ...retained.map((record) => record.turn_id),
          ...recoveries.map((record) => record.turn_id),
        ]);
        drafts = retainedPersistedAudioTurnPartials(draftRecords)
          .filter((record) => !completed.has(record.turn_id));
        prunePersistedAudioTurnPartials(draftStore, draftRecords, drafts);
      };
      turnRequest.onsuccess = () => {
        turnRecords = turnRequest.result;
        recover();
      };
      draftRequest.onsuccess = () => {
        draftRecords = draftRequest.result;
        recover();
      };
    },
  );
  for (const record of drafts) {
    if (record.capture_unconfirmed === true && !protectedDrafts.some(row => row.turn_id === record.turn_id)) {
      if (await writeAudioTurnDraft(record)) protectedDrafts.push(record);
    }
  }
  const protectedIds = new Set(protectedDrafts.map(record => record.turn_id));
  drafts = drafts.filter(record => !protectedIds.has(record.turn_id));
  recoveries = recoveries.filter(record => !protectedIds.has(record.turn_id));
  retained = retained.filter(record => !protectedIds.has(record.turn_id));
  for (const record of firstRenders) {
    if (record.hands_free === true) handsFreeTurns.add(record.turn_id);
    if (!acceptedAudioTurnFirstRenders.has(record.turn_id)) {
      acceptedAudioTurnFirstRenders.set(record.turn_id, record.first_render_wall_ms);
    }
  }
  // A store adopted late restores after the history read, which may already
  // have shown the server's copy of a turn; its first render is kept.
  const held = new Set(
    [...protectedDrafts, ...drafts, ...recoveries, ...retained]
      .map((record) => record.turn_id)
      .filter((turnId) => serverHeldAudioTurns.has(turnId)),
  );
  for (const turnId of held) {
    const record = retained.find((candidate) => candidate.turn_id === turnId);
    deletePersistedAudioTurn(turnId, record?.pending_since ?? null);
  }
  applyKeptAudioTurnFirstRenders();
  joinHandsFreeParts();
  const unsent = [...protectedDrafts, ...drafts, ...recoveries]
    .filter((record) => !held.has(record.turn_id) && !audioTurnOutbox.get(record.turn_id)?.protectedDraft)
    .sort((left, right) => (
      (left.createdAt ?? left.created_at) - (right.createdAt ?? right.created_at)
      || left.turn_id.localeCompare(right.turn_id)
    ));
  for (const record of unsent) rememberUnsentAudioTurnDraft(record);
  const current = [...audioTurnOutbox.entries()];
  const currentIds = new Set(current.map(([turnId]) => turnId));
  const restored = [];
  audioTurnOutbox.clear();
  for (const record of retained) {
    if (currentIds.has(record.turn_id) || held.has(record.turn_id)) continue;
    const entry = {
      turnId: record.turn_id,
      messages: record.messages,
      ownershipToken: record.ownership_token ?? null,
      sessionId: record.session_id ?? null,
      viewGeneration: conversationViewGeneration,
      pendingBubble: null,
      deliveryTimer: null,
      ackTimer: null,
      resolutionTimer: null,
      undelivered: false,
      ackChannel: null,
      createdAt: record.created_at,
      createdOrder: record.created_order,
      pendingSince: pendingSinceFromWall(record.pending_since),
      pendingSinceWallMs: Number.isFinite(record.pending_since)
        ? record.pending_since
        : null,
    };
    audioTurnOutbox.set(record.turn_id, entry);
    restored.push(entry);
  }
  for (const [turnId, entry] of current) audioTurnOutbox.set(turnId, entry);
  for (const entry of restored) ensurePendingAudioTurnBubble(entry);
  if (!restored.length || !channel || channel.readyState !== "open") return;
  const messages = restored.flatMap((entry) => entry.messages);
  queuedAudioTurns.unshift(...messages);
  flushQueuedAudioTurns();
}

let audioTurnOutboxHydrationState = "pending";
// A device store that did not open is opened again; its owner is told once that keeps failing.
const audioTurnStoragePatience = Reconnect.patience(Reconnect.MESSAGE_DELAYS_MS);
let audioTurnStorageTold = false;
let audioTurnOutboxHydration = hydrateAudioTurnOutbox();

VoiceStorage.attach({
  listening: () => !pushToTalk,
  pending: () => captureActive || heldTurnActive || unresolvedAudioTurnCount() > 0,
  async close() {
    voiceOutbox?.close();
    captureRecoveryStore?.close();
    (await audioTurnStorageDatabase)?.close();
    (await protectedAudioDraftDatabase)?.close();
  },
});

function hydrateAudioTurnOutbox() {
  audioTurnOutboxHydrationState = "pending";
  return rehydrateAudioTurnOutbox().then(
    () => {
      audioTurnOutboxHydrationState = "ready";
      audioTurnStoragePatience.stop();
      audioTurnStorageTold = false;
      return true;
    },
    (error) => {
      audioTurnOutboxHydrationState = "failed";
      warnAudioTurnStorage(error);
      if (audioTurnStoragePatience.failed(() => {
        void openScopedAudioTurnStorage(adoptLateAudioTurnStorage).then(adoptLateAudioTurnStorage);
      })) {
        audioTurnStorageTold = true;
        ensureAudioTurnAdmissionNotice();
      }
      return false;
    },
  );
}

async function setupAudioCapture(stream, microphoneDeliveredUs = null) {
  if (!stream) return;
  if (ledgerCapture(captureGraph) || ledgerCapture(captureStandbyGraph)) {
    // Its failure is the one the activation below meets and reports.
    if (!captureGraph) activatePreparedCaptureGraph().catch(() => {});
    if (ledgerCapture(captureGraph)) {
      try {
        // In the microphone's arrival task: its delivery time goes with it.
        attachCaptureSource(stream, microphoneDeliveredUs);
        resolveNativeMicrophone(captureGraph);
        noteCaptureGraphRecovered("active");
        return;
      } catch {
        handleCaptureGraphFailure(captureGraph, "mstp_attach_error");
      }
    }
  }
  if (
    !bufferedTurnMode
    && !captureActive
    && !captureArmRequested
    && captureStreamMode === "idle"
  ) {
    teardownAudioCapture();
  }
  const sourceLease = ++captureSourceLease;
  try {
    // A live graph takes the stream in this same turn: Chromium drops whatever
    // a source node is handed before its first pull, so a yield here is speech.
    if (!captureGraph) {
      await activatePreparedCaptureGraph();
      if (sourceLease !== captureSourceLease) return;
    }
    attachCaptureSource(stream);
    noteCaptureGraphRecovered("active");
    captureUnavailable = false;
    resumeAudioCaptureGraph();
    resumeRequestedAudioCapture();
  } catch (error) {
    if (sourceLease !== captureSourceLease) return;
    console.warn("[voice-turn capture unavailable]", error);
    const failedMode = bufferedTurnMode;
    if (pendingLedgerPress?.coldPress) abandonHeldPress();
    audioTurnAdmissionReserved = false;
    bufferedTurnMode = null;
    captureUnavailable = true;
    teardownAudioCapture({ closeGraph: true });
    if (failedMode === "hands-free" && !pushToTalk) {
      setLiveInputEnabled(true);
    } else if (failedMode) {
      heldTurnActive = false;
      pushCaptureOwned = false;
      failedVoiceGesturePending = true;
      voiceInputRequested = false;
      applyMicMode();
      Turn.endCapture();
      Turn.report(Turn.STATES.FAILED, "not_recorded");
      showAudioTurnCaptureFailedNotice();
      telemetry.enqueue({ name: "audio_turn_undelivered", outcome: "not_recorded" });
    }
  }
}

function resumeRequestedAudioCapture() {
  if (ledgerCapture(captureGraph)) return;
  if (captureRequested && bufferedTurnMode) {
    captureRequested = false;
    void startAudioTurnCapture(bufferedTurnMode);
  } else if (captureArmRequested && captureStreamMode === "idle") {
    beginPreRoll();
  } else startHandsFreePreRoll();
}

// The mode machine: batches for the gesture that is recording now, and the
// `done` of a stop no newer start overtook. A stopped run's own batches and
// `done` reach its record instead (`completeStoppingRun`).
// `finishedTurn`: the turn whose `done` this is, which hands-free listens on from.
function handleCaptureMessage(event, finishedTurn = null) {
  const data = event.data;
  if (data && data.done) {
    const stoppedMode = captureStreamMode;
    // An older stop cannot overrule the turn I started after it.
    if (
      stoppedMode !== "turn-stopping"
      && stoppedMode !== "pre-roll-stopping"
    ) return;
    captureStreamMode = "idle";
    if (stoppedMode === "pre-roll-stopping") clearHandsFreePreRoll();
    releasePushCaptureOwnershipIfIdle();
    void reconcileMicInputPolicy();
    if (captureArmRequested) beginPreRoll();
    else startHandsFreePreRoll();
    if (standbyPreparationPending) {
      prepareStandbyWhenQuiet(stoppedMode === "turn-stopping");
    }
    return;
  }
  if (!(data instanceof Int16Array)) return;
  if (captureStreamMode === "pre-roll") rememberHandsFreePreRoll(data);
  else if (captureStreamMode === "turn") capturedChunks.push(data);
}

/* A stopped run has answered: its turn goes on the wire, or its pre-roll is
 * dropped. Records leave in the order they stopped, so a turn's `end` is queued
 * before the next turn's held messages are released; once no stop is owed, the
 * mode machine takes the `done` it would have had with no newer start.
 */
function completeStoppingRun(record, outcome = { tail: "confirmed" }) {
  if (record.done || !stoppingTurns.includes(record)) return;
  record.completionOutcome = outcome.tail;
  record.done = true;
  let finishedTurn = null;
  while (stoppingTurns[0]?.done) {
    const finished = stoppingTurns.shift();
    clearTimeout(finished.watchdog);
    settleStoppedCapture(finished, { reopen: true });
    if (finished.kind !== "turn") continue;
    finishedTurn = finished;
  }
  releaseHeldAudioTurns();
  if (!stoppingTurns.length && captureStopping()) {
    handleCaptureMessage({ data: { done: true } }, finishedTurn);
  } else {
    // A newer run already records, so no mode ends here; what this stop held
    // back, the press's hold on the mic and the policy behind it, is let go of.
    releasePushCaptureOwnershipIfIdle();
    void reconcileMicInputPolicy();
  }
  noteStopsAnswered();
}

// Resolves once no stop is owed: every stopping turn is on the wire. Each stop's
// watchdog bounds the wait.
function whenStopsAnswered() {
  if (!stoppingTurns.length && !hasNativeReleasedTurn()) return Promise.resolve();
  return new Promise((resolve) => stopsAnsweredWaiters.push(resolve));
}

function noteStopsAnswered() {
  if (stoppingTurns.length || hasNativeReleasedTurn()) return;
  const waiters = stopsAnsweredWaiters;
  stopsAnsweredWaiters = [];
  for (const resolve of waiters) resolve();
  // After the path that answered the stop, which may itself be tearing down.
  if (captureTeardownDeferred) queueMicrotask(runDeferredCaptureTeardown);
}

// A failed attempt that owned the microphone while a stop was owed left the
// recorder for that stop; once it is answered the recorder goes, unless a newer
// attempt has taken the microphone or the owner is recording again.
function runDeferredCaptureTeardown() {
  if (!captureTeardownDeferred) return;
  captureTeardownDeferred = false;
  if (
    micTrack === null
    && connectionAttempt === null
    && !localCaptureDemanded()
    && !bufferedTurnMode
    && !captureActive
    && captureStreamMode !== "turn-stopping"
  ) teardownAudioCapture({ closeGraph: true });
}

function captureStopping() {
  return captureStreamMode === "turn-stopping" || captureStreamMode === "pre-roll-stopping";
}

// Lifecycle paths cannot wait for a `done`: each stopping turn goes on the wire
// with what it has, oldest first, and stopped pre-rolls are dropped.
function flushStoppingTurns({ persist = true, reconnect = true } = {}) {
  const records = stoppingTurns;
  stoppingTurns = [];
  for (const record of records) {
    clearTimeout(record.watchdog);
    settleStoppedCapture(record, { persist, reconnect });
  }
  releaseHeldAudioTurns();
  noteStopsAnswered();
}

function settleStoppedCapture(record, options) {
  if (record.kind === "draft") keepAudioTurnDraft(record);
  else if (record.kind === "turn") {
    if (record.completionOutcome === "unconfirmed" && !record.cancelled) {
      keepUncertainCapture(record, options);
    }
    else flushAudioTurn(record, options);
  }
}

// The producer never answered this stop, and past its own bound for a tail it
// is not going to: the run completes with what it delivered, unconfirmed.
function expireStoppingRun(record) {
  if (record.done || !stoppingTurns.includes(record)) return;
  console.warn("[voice-turn capture stop unanswered]");
  reportCaptureRun({ tail: "unconfirmed", gaps: 0 });
  completeStoppingRun(record, { tail: "unconfirmed" });
}

// A bounded wait ending is not evidence that the whole recording arrived.
// Preserve the audio already classified for this turn without publishing end.
function keepUncertainCapture(record, { reopen = false } = {}) {
  const entry = audioTurnOutbox.get(record.turnId);
  const draft = draftSource(record.turnId, entry, record.chunks);
  draft.captureUnconfirmed = true;
  record.chunks = [];
  record.heldMessages = null;
  discardAudioTurn(record.turnId, { persist: !draft.chunks.some(chunk => chunk.length) });
  const kept = keepAudioTurnDraft(draft);
  if (reopen) reopenLiveAfterCapture(record);
  const idle = !captureActive && stoppingTurns.length === 0
    && bufferedTurnMode === null && !audioTurnAdmissionReserved && !pendingVoiceAdmission;
  if (idle) {
    Turn.reset();
    if (!kept) Turn.report(Turn.STATES.FAILED, "not_recorded");
  }
  if (!kept) showAudioTurnCaptureFailedNotice();
}

/* A capture producer, as the call sites below use it:
 *   post({cmd, run, stop, at})  start or stop recording (`at`: epoch ms)
 *   attach(stream)              take the microphone, synchronously, in this task
 *   detach()                    let go of it
 *   resume()                    wake whatever renders the capture
 *   close()                     release everything it owns, synchronously
 * plus `source`, the attached microphone (or null), and a failure path into
 * `handleCaptureGraphFailure`. The worklet kind also exposes `context`, `node`,
 * `meter` and `nodeConnected`; the track-processor kind exposes `level`.
 */
async function createCaptureGraph(generation) {
  if (trackProcessorCaptureSupported()) {
    try {
      return createTrackProcessorCaptureGraph();
    } catch (error) {
      reportCaptureBackend(null, "fallback", "construction_failed");
      pinWorkletCapture();
      console.warn("[voice-turn track-processor capture unavailable]", error);
    }
  }
  return createRenderCaptureGraph();
}

// A graph whose turns the worker's ledger cuts: the track processor, or the worklet producer
// that replaced the page's own worklet recording (design revision 9).
function ledgerCapture(graph) {
  return Boolean(graph?.ledger);
}

// After a track-processor failure the worklet builds every later graph on this
// page, so a track-processor standby already prepared is discarded, not promoted.
function pinWorkletCapture() {
  captureWorkletPinned = true;
  captureWorkletAutoPinned = true;
  if (captureStandbyGraph?.kind !== "mstp") return;
  const standby = captureStandbyGraph;
  captureStandbyGraph = null;
  closeCaptureGraph(standby);
}

const CAPTURE_STOP_WATCHDOG_MS = 13_000;
// How long after a release a worklet turn keeps rendered audio. It must exceed the engine's
// capture-to-render delay, which nothing checks at run time: on Chromium with a platform buffer
// of 10 ms or less and a device latency within 30 ms it does (the ledger reports which,
// `capture.tail_claim`); on WebKit and Firefox it is unmeasured. Not BOUNDARY_MARGIN_MS, which
// is the native path's allowance for a clock-mapping error it verifies.
const RENDER_TAIL_MS = 100;

const coldLedgerMicrophone = {
  shouldWait: () => (!voiceCaptureWasLive || (silentEngineReplaced && captureEngineStopped())) && !hangUpInProgress(),
  reserveTimeout: () => Turn.reserveCaptureFailure?.(),
  start() {
    window.Companion?.setMicrophoneNotice?.("starting");
    void reconcileMicInputPolicy();
    return startVoiceInput();
  },
  end(outcome, id, held, reason, reportTimeout) {
    if (externalNativeId === id && outcome !== "live") externalNativeId = null;
    if (reason === "startup_timeout") {
      if (reportTimeout?.()) {
        if (audioTurnCaptureFailedBubble?.dataset.voiceCaptureFailed === "microphoneNoAudio") {
          audioTurnCaptureFailedBubble.remove();
          audioTurnCaptureFailedBubble = null;
        }
        window.Companion?.setMicrophoneNotice?.("no-audio");
      } else {
        window.Companion?.setMicrophoneNotice?.(null, "starting");
        showAudioTurnCaptureFailedNotice("microphoneNoAudio");
      }
    } else if (outcome === "not-recorded") {
      if (held) Turn.captureFailed();
      window.Companion?.setMicrophoneNotice?.("not-ready");
      replaceStoppedCaptureEngine();
    } else {
      window.Companion?.setMicrophoneNotice?.(null, "starting");
    }
    void reconcileMicInputPolicy();
    if (standbyPreparationPending) prepareStandbyWhenQuiet();
  },
};

function createRenderCaptureGraph() {
  const worker = createCaptureWorker();
  const graph = {
    kind: "worklet", worker, source: null, level: 0, closed: false,
    fallbackReason: captureWorkletAutoPinned ? null : trackProcessorUnavailable(),
    get context() { return graph.ledger?.renderContext ?? null; },
    get node() { return graph.ledger?.renderNode ?? null; },
    // The render node is connected to the destination as soon as it exists.
    get nodeConnected() { return Boolean(graph.ledger?.renderNode); },
    attach(stream, microphoneDeliveredUs = null) {
      const id = graph.ledger.attach(stream, {microphoneDeliveredUs});
      graph.source = {id, mediaStream: stream, track: stream.getAudioTracks()[0]};
      if (graph.fallbackReason) {
        reportCaptureBackend(graph, "fallback", graph.fallbackReason);
        graph.fallbackReason = null;
      }
      return graph.source;
    },
    detach() { graph.ledger.detach(); graph.source = null; },
    park(cancelFailedGesture, drain = false, atUs = captureClockUs(), hide) {
      graph.ledger.park(atUs, cancelFailedGesture, {drain, hide});
      graph.source = null;
    },
    resume() { graph.ledger.resumeRender(); },
    close() {
      graph.closed = true;
      graph.ledger.close();
    },
  };
  graph.ledger = captureRuntime.graph({worker, producer: "render", tailMs: RENDER_TAIL_MS,
    pushToTalk: () => pushToTalk,
    allowBackgroundCapture: keepAudioGraphOnHide,
    admit: intent => admitNativeGesture(graph, intent),
    streamCapture: () => voiceStreamCapture(graph),
    onInput: event => applyNativeInput(graph, event),
    onEffect: effect => applyGraphEffect(graph, effect),
    coldMicrophone: coldLedgerMicrophone,
  });
  // Its node exists once the worklet module has loaded, possibly after activation.
  void graph.ledger.renderReady?.then(() => { if (captureGraph === graph) syncCaptureGraphGlobals(); }, () => {});
  return graph;
}

// The capture worker, or the same capture core on the page once a worker could not be created,
// failed to load or never came up on this page (design R9, the lead's ruling of 2026-11-25).
let captureWorkerUnavailable = false;

function createCaptureWorker() {
  if (!captureWorkerUnavailable) {
    try {
      return new Worker("/capture-v62/mic-capture-worker.js", {type: "module"});
    } catch (error) {
      captureWorkerUnavailable = true;
      console.warn("[voice-turn capture worker unavailable]", error);
    }
  }
  return new CaptureV62.PageCaptureWorker();
}

function createTrackProcessorCaptureGraph() {
  const worker = createCaptureWorker();
  const graph = {
    kind: "mstp", worker, source: null, level: 0, closed: false,
    attach(stream, microphoneDeliveredUs = null) {
      const track = stream.getAudioTracks()[0];
      const request = voiceMicrophoneRequest;
      const microphoneGrantedUs = request?.stream?.getAudioTracks()[0] === track
        ? request.microphoneGrantedUs : microphoneDeliveredUs;
      const id = graph.ledger.attach(stream, {microphoneDeliveredUs, microphoneGrantedUs});
      graph.source = {id, mediaStream: stream, track: stream.getAudioTracks()[0]};
      return graph.source;
    },
    detach() { graph.ledger.detach(); graph.source = null; },
    park(cancelFailedGesture, drain = false, _atUs, hide) {
      graph.ledger.park(captureClockUs(), cancelFailedGesture, {drain, hide});
      graph.source = null;
    },
    resume() { graph.ledger.resumeRender(); },
    close() {
      graph.closed = true;
      graph.ledger.close();
    },
  };
  graph.ledger = captureRuntime.graph({worker, producer:"native-marked", tailMs:RENDER_TAIL_MS,
    pushToTalk: () => pushToTalk,
    allowBackgroundCapture: keepAudioGraphOnHide,
    admit: intent => admitNativeGesture(graph, intent),
    streamCapture: () => voiceStreamCapture(graph),
    onInput: event => applyNativeInput(graph, event),
    onEffect: effect => applyGraphEffect(graph, effect),
    coldMicrophone: coldLedgerMicrophone,
  });
  return graph;
}

/* The worklet echoes no run, but its port is FIFO and every `stop` it takes is
 * answered by one `done` after that stop's last batch. So a batch belongs to
 * the oldest stop still owed a `done`, if any, and otherwise to the gesture
 * recording now. A stop with no record (a discarded draft, a teardown) owns its
 * batches too, and they are dropped.
 */
function handleWorkletCaptureMessage(graph, event) {
  const data = event.data;
  const owed = graph.pendingStops;
  if (data?.done) {
    if (!owed.length) {
      handleCaptureMessage(event);
      return;
    }
    const record = owed.shift();
    // A record a lifecycle path already flushed is answered like a recordless stop.
    if (record && stoppingTurns.includes(record)) completeStoppingRun(record);
    else if (!stoppingTurns.length) handleCaptureMessage(event);
    return;
  }
  if (!(data instanceof Int16Array)) return;
  if (!owed.length) {
    handleCaptureMessage(event);
    return;
  }
  const head = owed[0];
  if (head?.chunks && stoppingTurns.includes(head)) head.chunks.push(data);
}

// Gaps and unconfirmed tails are reported, never failed. The server's client
// telemetry schema does not name them yet, so they stay on this device.
// The track processor's run report (`runReport` in the worker); null on the worklet.
const CAPTURE_RUN_REPORT_KEYS = [
  "droppedAtStart", "firstRecord", "startAt", "tailBy", "anchored", "anchorWindow",
  "sourceFirstTimestampsUs", "sourceFirstDurationsUs", "sourceSampleRates",
  "readsTotal", "readsWaited", "stopCommand", "cut",
];

function reportCaptureRun(data) {
  const { tail, gaps } = data;
  if (tail === "unconfirmed") console.warn("[voice-turn capture tail unconfirmed]");
  const detail = { tail: String(tail), gaps: Number(gaps) || 0 };
  for (const key of CAPTURE_RUN_REPORT_KEYS) detail[key] = data[key] ?? null;
  window.dispatchEvent(new CustomEvent("therapy:capture-run", { detail }));
}

async function createWorkletCaptureGraph(generation) {
  workletDockLoaded ??= CaptureV62.loadWorkletDock();
  await workletDockLoaded;
  window.VoiceDock?.init?.({ onQuickTap: showHoldToTalkHint });
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) {
    throw new Error("Web Audio capture is unavailable");
  }
  const context = new AudioContextClass({ sampleRate: AUDIO_TURN_RATE });
  try {
    const source = await warmWorkletSource();
    const moduleUrl = URL.createObjectURL(new Blob([source], { type: "text/javascript" }));
    try {
      await context.audioWorklet.addModule(moduleUrl);
    } finally {
      URL.revokeObjectURL(moduleUrl);
    }
    if (generation !== captureGraphGeneration) {
      void context.close().catch(() => {});
      return null;
    }
    const node = new AudioWorkletNode(context, "mic-capture");
    const graph = {
      kind: "worklet",
      context,
      node,
      closing: false,
      dead: false,
      onContextError: null,
      onStateChange: null,
      onProcessorError: null,
      source: null,
      meter: null,
      nodeConnected: false,
      pendingStops: [], // the record each outstanding `stop` belongs to, oldest first
      post({ cmd }) {
        node.port.postMessage(cmd);
      },
      attach(stream) {
        const nextSource = context.createMediaStreamSource(stream);
        try { graph.source?.disconnect(); } catch { /* already detached */ }
        try {
          nextSource.connect(node);
          if (graph.meter?.context !== context) {
            graph.meter = context.createAnalyser();
            graph.meter.fftSize = 512;
            graph.meter.smoothingTimeConstant = 0.8;
          }
          nextSource.connect(graph.meter);
          // The worklet emits no audio; this connection only keeps the graph pulling.
          if (!graph.nodeConnected) {
            node.connect(context.destination);
            graph.nodeConnected = true;
          }
        } catch (error) {
          try { nextSource.disconnect(); } catch { /* incomplete connection */ }
          throw error;
        }
        graph.source = nextSource;
        return nextSource;
      },
      detach() {
        try { graph.source?.disconnect(); } catch { /* already detached */ }
        graph.source = null;
      },
      resume() {
        if (context.state === "running") return;
        void context.resume().catch((error) => {
          console.warn("[voice-turn graph resume failed]", error);
        });
      },
      close() {
        graph.closing = true;
        if (graph.onContextError) {
          context.removeEventListener("error", graph.onContextError);
        }
        if (graph.onStateChange) {
          context.removeEventListener("statechange", graph.onStateChange);
        }
        if (graph.onProcessorError) {
          node.removeEventListener("processorerror", graph.onProcessorError);
        }
        node.port.onmessage = null;
        try { node.disconnect(); } catch { /* not connected */ }
        void context.close().catch((error) => {
          console.warn("[voice-turn graph cleanup failed]", error);
        });
      },
    };
    graph.onContextError = () => handleCaptureGraphFailure(graph, "context_error");
    graph.onStateChange = () => {
      if (context.state === "closed") {
        handleCaptureGraphFailure(graph, "unexpected_close");
      }
    };
    graph.onProcessorError = () => handleCaptureGraphFailure(graph, "processor_error");
    context.addEventListener("error", graph.onContextError);
    context.addEventListener("statechange", graph.onStateChange);
    node.addEventListener("processorerror", graph.onProcessorError);
    node.port.onmessage = (event) => handleWorkletCaptureMessage(graph, event);
    return graph;
  } catch (error) {
    void context.close().catch(() => {});
    throw error;
  }
}

function noteCaptureGraphRecovered(role) {
  const pending = role === "active"
    ? captureActiveGraphRecoveryPending
    : captureStandbyGraphRecoveryPending;
  if (!pending) return;
  if (role === "active") captureActiveGraphRecoveryPending = false;
  else captureStandbyGraphRecoveryPending = false;
  if (!unmatchedCaptureGraphFailures) return;
  unmatchedCaptureGraphFailures -= 1;
  telemetry.enqueue({ name: "audio_capture_graph", outcome: "recovered" });
}

function handleCaptureGraphFailure(graph, reason) {
  if (!graph || graph.dead) return;
  const active = captureGraph === graph;
  const standby = captureStandbyGraph === graph;
  if (!active && !standby) return;
  graph.dead = true;
  // A worker that cannot load fails every graph built before that was known: one failure.
  const known = captureWorkerUnavailable && ["worker_error", "worker_not_ready"].includes(reason)
    && ledgerCapture(graph) && !(graph.worker instanceof CaptureV62.PageCaptureWorker);
  if (!known) {
    telemetry.enqueue({name: "audio_capture_graph", outcome: "failed"});
    unmatchedCaptureGraphFailures += 1;
  }
  console.warn(`[voice-turn capture graph failed: ${reason}]`);
  if (ledgerCapture(graph)) {
    if (["worker_error", "worker_not_ready"].includes(reason) && !(graph.worker instanceof CaptureV62.PageCaptureWorker)) {
      captureWorkerUnavailable = true;
    }
    const fallbackReason = reason === "mstp_attach_error" ? "attach_failed"
      : ["worker_error", "worker_not_ready"].includes(reason) ? "worker_failed"
      : CAPTURE_BACKEND_ENUMS.capture_reason.has(reason) ? reason : "producer_fault";
    reportCaptureBackend(graph, graph.kind === "mstp" ? "fallback" : "failed", fallbackReason);
    if (graph.kind === "mstp") pinWorkletCapture();
    if (active) {
      if (reason === "mstp_attach_error") holdColdPressForRebuild(graph);
      if (reason === "startup_timeout") {
        silentEngineReplaced = true;
        dropSilentMicrophone();
      }
      retireNativeCapture({failed: true});
      captureActiveGraphRecoveryPending = true;
      captureUnavailable = true;
      mountRebuildDock();
    }
    if (standby) captureStandbyGraphRecoveryPending = true;
    if (!active) graph.close();
  } else {
    if (active) {
      flushStoppingTurns();
      const hadGesture = captureActive || captureRequested || Boolean(bufferedTurnMode);
      let draft = null;
      if (captureActive) {
        const abandonedId = audioTurnId;
        draft = preserveAudioTurnAsUnsentDraft({captureUnconfirmed: true});
        captureRuntime.abandonLegacy(abandonedId);
      }
      captureActiveGraphRecoveryPending = true;
      captureGraph = null;
      captureStreamMode = "idle";
      captureRequested = false;
      bufferedTurnMode = null;
      captureArmRequested = false;
      audioTurnAdmissionReserved = false;
      heldTurnActive = false;
      pushCaptureOwned = false;
      failedVoiceGesturePending = hadGesture;
      clearHandsFreePreRoll();
      applyMicMode();
      if (draft) {
        failedCaptureRecoveryTurn = {turnId: draft.turn_id};
        Turn.reset();
      } else if (hadGesture) {
        showAudioTurnCaptureFailedNotice();
        Turn.captureFailed();
      }
    }
    if (standby) captureStandbyGraphRecoveryPending = true;
    graph.close();
  }
  if (standby) captureStandbyGraph = null;
  syncCaptureGraphGlobals();
  prepareStandbyWhenQuiet();
}

// After the app was away, iOS can leave a microphone that says it is live and delivers nothing.
// Offered to the next graph it would fail that one too, so a new one is opened. That is quiet:
// a message lost to the silence stays told until the next press.
function dropSilentMicrophone() {
  if (!micTrack) return;
  abandonVoiceMicrophoneRequest();
  micTrack.stop();
  micTrack = null;
  stopMicLevel();
  if (micSenderRoute) void queueMicSenderTrack(micSenderRoute, null).catch(() => {});
  queueMicrotask(() => {
    if (voiceMicrophoneEnabled && !micTrack && !hangUpInProgress()) void requestVoiceMicrophone(null, {quiet: true});
  });
}

// For the button that offers to try again: everything is opened anew inside the tap.
function restartMicrophone() {
  cancelVoiceMicrophoneRequest();
  micTrack?.stop();
  micTrack = null;
  stopMicLevel();
  teardownAudioCapture({closeGraph: true, closeStandby: true});
  void prepareStandbyCaptureGraph();
  return startVoiceInput();
}

function prepareStandbyCaptureGraph() {
  if (captureStandbyGraph) return Promise.resolve(captureStandbyGraph);
  if (captureGraphPromise) return captureGraphPromise;
  captureUnavailable = false;
  const generation = captureGraphGeneration;
  const publish = (graph) => {
    if (!graph) return null;
    if (generation !== captureGraphGeneration) {
      closeCaptureGraph(graph);
      return null;
    }
    // Built before a failure pinned the worklet: never published.
    if (graph.kind === "mstp" && captureWorkletPinned) {
      closeCaptureGraph(graph);
      return publish(createRenderCaptureGraph());
    }
    captureStandbyGraph = graph;
    noteCaptureGraphRecovered("standby");
    return graph;
  };
  const preparation = createCaptureGraph(generation).then(publish);
  captureGraphPromise = preparation;
  // Built, hands-free leaves the live sender; failed, it falls back to it.
  const settled = () => {
    if (captureGraphPromise === preparation) captureGraphPromise = null;
    void reconcileMicInputPolicy();
  };
  preparation.then(settled, settled);
  return preparation;
}

// A press made while no capture graph exists (a rebuild after a failure): held with its own press
// time, and its release or cancel, until the next ledger graph is live, then replayed into it.
let pendingLedgerPress = null;

function voiceEventPressUs(event) {
  if (Number.isFinite(event.detail?.pressAt)) return event.detail.pressAt * 1000;
  const stamp = event.timeStamp;
  return Number.isFinite(stamp) && stamp >= 0 && stamp <= performance.now()
    ? (performance.timeOrigin + stamp) * 1000 : captureClockUs();
}

function holdLedgerPress(event) {
  if (pendingLedgerPress?.dockId || pendingLedgerPress?.mode) return false;
  const pressUs = voiceEventPressUs(event);
  pendingLedgerPress = {pressUs: pendingLedgerPress?.pressUs ?? pressUs, mode: event.detail.mode, end: null};
  resumeAudioCaptureGraph();
  void startVoiceInput();
  return true;
}

// While no graph exists the dock stays: its gestures are held for the next graph.
let rebuildDock = null;
let holdToTalkToast = null;
let micNoticeVisibleAtPress = false;

function isMicrophoneNoticeVisible() {
  const notice = $("microphone-notice");
  return Boolean(notice && !notice.classList.contains("sr-only"));
}

function dismissHoldToTalkHint() {
  micNoticeVisibleAtPress = false;
  holdToTalkToast?.cancel?.();
  holdToTalkToast = null;
}

function showHoldToTalkHint() {
  const suppressed = isMicrophoneNoticeVisible() || micNoticeVisibleAtPress;
  micNoticeVisibleAtPress = false;
  if (suppressed) return;
  dismissHoldToTalkHint();
  holdToTalkToast = window.Toast?.show?.({
    message: I18n.t("talk"),
    duration: 2000,
    noticeKey: "hold-to-talk",
  }) ?? null;
}

function bindVoiceDock(dock) {
  return {
    ...dock,
    startTyping(options) {
      dismissHoldToTalkHint();
      return dock.startTyping(options);
    },
    setMicLevel() {},
  };
}

function holdColdPressForRebuild(graph) {
  if (pendingLedgerPress) return;
  const coldPress = graph.ledger.takeColdPress();
  if (!coldPress) return;
  const {arm, promote} = coldPress;
  const dockId = externalNativeId === arm.id ? null : arm.id;
  const contact = dockId ? window.VoiceDock?.openContact() : null;
  const latched = dockId ? Boolean(window.VoiceDock?.isLatched?.() || promote?.latched) : Boolean(promote?.latched);
  pendingLedgerPress = {pressUs: arm.pressUs, mode: promote?.mode ?? null, latched,
    end: null, dockId, contact, coldPress};
  if (!dockId) externalNativeId = null;
}

function coldDockContact(pending, contact) {
  if (!pending?.coldPress || !pending.dockId) return null;
  return {id: pending.dockId, mode: pending.mode, latched: Boolean(pending.latched),
    contact, deliveredUs: pending.coldPress.arm.deliveredUs};
}

function mountRebuildDock() {
  if (captureGraph || rebuildDock) return;
  const held = coldDockContact(pendingLedgerPress, pendingLedgerPress?.contact);
  rebuildDock = CaptureV62.mountVoiceDock({
    handsFree: !pushToTalk, input: holdDockInput, held, onQuickTap: showHoldToTalkHint,
    allowClickToRecord: false,
  });
  window.VoiceDock = bindVoiceDock(rebuildDock);
}

function holdDockInput(event) {
  const ending = ["release", "cancel", "draft"].includes(event.type);
  if (event.type === "arm") {
    // Refused now, as the admission refuses it, not held and refused at replay. This dock
    // exists only while a graph is rebuilt, so capture being unavailable is not a refusal here.
    const full = audioTurnStorageFull();
    // A press already held keeps its place until it is replayed; another is refused, not put over it.
    if (full || hangUpInProgress() || pendingLedgerPress) {
      if (full) showAudioTurnStorageFullNotice();
      else if (pendingLedgerPress) showAudioTurnPressStillHeldNotice();
      rebuildDock?.effect({type: "refused", id: event.id});
      return;
    }
    pendingLedgerPress = {pressUs: event.pressUs, mode: null, end: null, dockId: event.id};
    resumeAudioCaptureGraph();
    void startVoiceInput();
  } else if (event.type === "promote" && pendingLedgerPress) {
    if (event.mode === "hold") dismissHoldToTalkHint();
    pendingLedgerPress.mode = event.mode;
    if (event.latched === true) pendingLedgerPress.latched = true;
    if (pendingLedgerPress.coldPress) {
      if (event.mode === "tap") {
        pendingLedgerPress = null;
        rebuildDock?.effect({type: "not-recorded", id: event.id});
        coldLedgerMicrophone.end("not-recorded", event.id, false);
        mountGraphDockOnceNothingIsHeld();
        return;
      }
      pendingLedgerPress.coldPress.promote = event;
    }
    // The graph built for the arm may have failed since: the press waits on the next one, which
    // replays it or, failing, abandons it (abandonHeldPress).
    if (!captureGraph) resumeAudioCaptureGraph();
    replayLedgerPress();
  } else if (event.type === "promote" && !captureGraph) {
    if (event.mode === "hold") dismissHoldToTalkHint();
    // Its arm was cleared when the rebuild failed, and the owner held on: the turn that begins
    // here has no graph to reach, so it ends once as a capture failure (v62 join Q7).
    rebuildDock?.effect({type: "not-recorded", id: event.id});
    showAudioTurnCaptureFailedNotice();
  } else if (ending && pendingLedgerPress) {
    // Cancelled before it became a turn: nothing to replay. A held press ends at its own end,
    // as nothing of it was captured: a rebuild need not ever settle.
    if (pendingLedgerPress.coldPress) endHeldPress(event.type !== "release");
    else if (!pendingLedgerPress.mode) pendingLedgerPress = null;
    else if (pendingLedgerPress.mode === "hold" || event.type === "cancel") endHeldPress(event.type === "cancel");
    else pendingLedgerPress.end = {cancelled: event.type === "cancel", draft: event.type === "draft", atUs: event.atUs};
  } else if (ending && externalNativeId) {
    // The gesture was already replayed into the new graph: its end goes there too.
    finishExternalNativeGesture({detail: {cancelled: event.type === "cancel", draft: event.type === "draft"}});
  } else if (event.type === "interrupt" && pendingLedgerPress) {
    // A press that became a turn ends with an outcome; an arm alone was never a turn.
    if (pendingLedgerPress.coldPress) endHeldPress(true);
    else if (pendingLedgerPress.mode) abandonHeldPress();
    else pendingLedgerPress = null;
  }
  mountGraphDockOnceNothingIsHeld();
}

// The rebuild dock stays over a live graph only while it holds a press for it.
function mountGraphDockOnceNothingIsHeld() {
  if (rebuildDock && !pendingLedgerPress && ledgerCapture(captureGraph)) mountNativeDock(captureGraph);
  if (!pendingLedgerPress && standbyPreparationPending) prepareStandbyWhenQuiet();
}

// A held press that will not reach a graph ends as a capture failure.
function abandonHeldPress(pending = pendingLedgerPress) {
  if (!pending) return;
  if (pending === pendingLedgerPress) pendingLedgerPress = null;
  rebuildDock?.effect({type: "not-recorded", id: pending.dockId});
  if (pending.coldPress) {
    if (pending.mode === "hold") pending.coldPress.reportTimeout?.();
    window.Companion?.setMicrophoneNotice?.(null, "starting");
  } else if (pending.mode === "hold") Turn.captureFailed();
  showAudioTurnCaptureFailedNotice();
  if (standbyPreparationPending) prepareStandbyWhenQuiet();
}

// A cancel ends it as any cancelled hold ends; a release, as a capture failure.
function endHeldPress(cancelled) {
  if (!cancelled) {
    abandonHeldPress();
    return;
  }
  const {dockId, coldPress} = pendingLedgerPress;
  pendingLedgerPress = null;
  rebuildDock?.effect({type: "discarded", id: dockId});
  if (coldPress) coldLedgerMicrophone.end("discarded", coldPress.arm.id, false);
  else if (standbyPreparationPending) prepareStandbyWhenQuiet();
}

function closeRebuildDock() {
  rebuildDock?.close();
  rebuildDock = null;
}

function replayLedgerPress() {
  const pending = pendingLedgerPress;
  if (!pending || !ledgerCapture(captureGraph)) return;
  if (pending.coldPress) {
    if (!captureGraph.source) return;
    pendingLedgerPress = null;
    const held = coldDockContact(pending, rebuildDock?.openContact());
    if (!held) externalNativeId = pending.coldPress.arm.id;
    mountNativeDock(captureGraph, held);
    captureGraph.ledger.restoreColdPress(pending.coldPress);
    return;
  }
  if (!pending.mode) return;
  pendingLedgerPress = null;
  // Held across a rebuild: the new graph's source came up after the press.
  if (!armExternalNativeGesture(pending.pressUs, true)) {
    abandonHeldPress(pending);
    if (rebuildDock) mountNativeDock(captureGraph);
    return;
  }
  startExternalNativeGesture(
    {detail: {mode: pending.mode, latched: Boolean(pending.latched || rebuildDock?.isLatched?.())}, preventDefault() {}},
    {latchedTap: !pending.dockId},
  );
  if (pending.end) finishExternalNativeGesture({detail: pending.end});
  else if (rebuildDock && pending.dockId && externalNativeId) {
    // Still open: the graph's dock carries it from here, under the graph's id for it.
    const held = {
      id: externalNativeId,
      mode: pending.mode,
      latched: Boolean(pending.latched || rebuildDock.isLatched?.()),
      contact: rebuildDock.openContact(),
    };
    externalNativeId = null;
    mountNativeDock(captureGraph, held);
    return;
  }
  if (rebuildDock) mountNativeDock(captureGraph);
}

function activatePreparedCaptureGraph() {
  if (captureGraph) return Promise.resolve();
  if (!captureStandbyGraph) {
    return prepareStandbyCaptureGraph().then((graph) => {
      if (!graph) throw new Error("Voice capture preparation was superseded");
      return activatePreparedCaptureGraph();
    });
  }
  captureGraph = captureStandbyGraph;
  captureStandbyGraph = null;
  syncCaptureGraphGlobals();
  captureUnavailable = false;
  if (ledgerCapture(captureGraph)) {
    void reconcileMicInputPolicy();
    mountNativeDock(captureGraph);
    // A microphone already live goes to the new graph at once.
    if (micTrack?.readyState === "live" && !captureGraph.source) {
      try {
        attachCaptureSource(new MediaStream([micTrack]));
        resolveNativeMicrophone(captureGraph);
      } catch {
        const trackProcessor = captureGraph.kind === "mstp";
        handleCaptureGraphFailure(captureGraph, "mstp_attach_error");
        if (!captureGraph) {
          // A graph that cannot take the microphone fails its activation. The track processor
          // falls back to the worklet once; this track is not offered to another graph by itself.
          if (trackProcessor) return activatePreparedCaptureGraph();
          captureRefusedTrack = micTrack;
          return Promise.reject(new Error("Voice capture graph could not take the microphone"));
        }
      }
    }
    replayLedgerPress();
  }
  prepareStandbyWhenQuiet();
  return Promise.resolve();
}

// Opening an AudioContext while capture starts glitches every live sink in the
// renderer (2026-10-10: 7/16 runs vs 0/10 once deferred), so the next
// conversation's graph is built only once nothing is being captured.
function captureIsQuiet(turnJustEnded) {
  if (
    captureGraph?.ledger?.waitingForMicrophone
    || pendingLedgerPress
    || [...nativeRows.values()].some(row => row.graph === captureGraph)
    || bufferedTurnMode
    || captureActive
    || captureRequested
    || failedVoiceGesturePending
  ) return false;
  if (captureStreamMode === "turn" || captureStreamMode === "turn-stopping") return false;
  // Hands-free pre-roll may already hold speech; its quiet is the moment a turn
  // has just ended. A failed graph cannot produce that boundary, so its absence
  // is quiet enough to rebuild. Push-to-talk is quiet whenever nothing is armed.
  if (!pushToTalk) {
    return turnJustEnded || (captureActiveGraphRecoveryPending && captureGraph === null);
  }
  return !captureArmRequested && captureStreamMode === "idle";
}

function prepareStandbyWhenQuiet(turnJustEnded = false) {
  standbyPreparationPending = true;
  const generation = captureGraphGeneration;
  // A macrotask later: a press made in the same task as the click has armed by then.
  setTimeout(() => {
    if (
      !standbyPreparationPending
      || generation !== captureGraphGeneration // released since: build nothing
      || !captureIsQuiet(turnJustEnded)
    ) return;
    standbyPreparationPending = false;
    const preparation = (
      !captureGraph && micTrack && captureActiveGraphRecoveryPending && micTrack !== captureRefusedTrack
        ? restoreCaptureGraphWhenQuiet()
        : prepareStandbyCaptureGraph()
    );
    void preparation.catch((error) => {
      console.warn("[voice-turn standby warm-up failed]", error);
    });
  }, 0);
}

async function restoreCaptureGraphWhenQuiet() {
  const track = micTrack;
  const sourceLease = ++captureSourceLease;
  await activatePreparedCaptureGraph();
  if (
    sourceLease !== captureSourceLease
    || track !== micTrack
    || track?.readyState !== "live"
    || !captureGraph
  ) return;
  attachCaptureSource(new MediaStream([track]));
  noteCaptureGraphRecovered("active");
  captureUnavailable = false;
  resumeAudioCaptureGraph();
  resumeRequestedAudioCapture();
}

// After an engine that never delivered, a press made while its successor is still stopped waits for
// the first sound: an engine starts with a new clock, and a press placed on the old one is sent empty.
let silentEngineReplaced = false;

function captureEngineStopped() {
  const context = captureGraph?.ledger?.renderContext;
  return !!context && context.state !== "running";
}

// The finished touch asked the engine to start. One still stopped after this long does not come
// back, so the next press gets a new engine and a new microphone.
const CAPTURE_ENGINE_START_MS = 1_500;

function replaceStoppedCaptureEngine() {
  const graph = captureGraph;
  if (!captureEngineStopped()) return;
  setTimeout(() => {
    if (graph === captureGraph && captureEngineStopped()) handleCaptureGraphFailure(graph, "startup_timeout");
  }, CAPTURE_ENGINE_START_MS);
}

// iOS stops the audio engine while the app is away and starts it again only when a touch ends.
for (const type of ["pointerup", "touchend", "keyup"]) {
  document.addEventListener(type, () => {
    playLiveReplies();
    void drainOwedArchivedReplies();
    captureGraph?.resume?.();
    captureStandbyGraph?.resume?.();
  }, {capture: true, passive: true});
}

function resumeAudioCaptureGraph() {
  if (!captureGraph) {
    if (!captureStandbyGraph && trackProcessorCaptureSupported()) {
      try {
        captureGraph = createTrackProcessorCaptureGraph();
        mountNativeDock(captureGraph);
        syncCaptureGraphGlobals();
        return;
      } catch (error) {
        reportCaptureBackend(null, "fallback", "construction_failed");
        pinWorkletCapture();
        console.warn("[voice-turn track-processor capture unavailable]", error);
      }
    }
    const activation = activatePreparedCaptureGraph();
    if (captureGraph) resumeAudioCaptureGraph();
    else {
      void activation
        .then(resumeAudioCaptureGraph)
        .catch((error) => {
          console.warn("[voice-turn graph warm-up failed]", error);
          // Only a turn that was not cancelled fails; an arm never became one (R46 11).
          if (captureGraph) return;
          if (pendingLedgerPress?.coldPress || (pendingLedgerPress?.mode && !pendingLedgerPress.end?.cancelled)) {
            abandonHeldPress();
          }
          else pendingLedgerPress = null;
        });
    }
    return;
  }
  captureGraph.resume();
}

// The globals mirror the active producer for the code and diagnostics that
// predate the producer seam; only the worklet kind has a context and a node.
function syncCaptureGraphGlobals() {
  captureContext = captureGraph?.context ?? null;
  captureNode = captureGraph?.node ?? null;
  captureSource = captureGraph?.source ?? null;
  captureMeter = captureGraph?.meter ?? null;
  captureNodeConnected = captureGraph?.nodeConnected ?? false;
}

function attachCaptureSource(stream, microphoneDeliveredUs = null) {
  if (!captureGraph) {
    throw new Error("Voice capture graph is not ready");
  }
  captureGraph.attach(stream, microphoneDeliveredUs);
  syncCaptureGraphGlobals();
}

function closeCaptureGraph(graph) {
  graph?.close();
}

function teardownAudioCapture({ closeGraph = false, closeStandby = false } = {}) {
  if (ledgerCapture(captureGraph)) retireNativeCapture();
  failedCaptureRecoveryTurn = null;
  captureTeardownDeferred = false; // this teardown supersedes one held for a stop
  const restoreArmedSender = pushToTalk && captureArmRequested
    ? micSenderRoute
    : null;
  captureSourceLease += 1;
  micInputPolicyLease += 1;
  stopAudioTurnPartialPersistence();
  captureActive = false;
  captureRequested = false;
  captureArmRequested = false;
  pushCaptureOwned = false;
  failedVoiceGesturePending = false;
  // A turn still stopping is a message; nothing will answer its stop now.
  flushStoppingTurns({ reconnect: false });
  applyMicMode();
  captureCancelled = false;
  audioTurnHeldMessages = null;
  const wasStreaming = captureStreamMode !== "idle";
  captureStreamMode = "idle";
  capturedChunks = [];
  clearHandsFreePreRoll();
  if (wasStreaming) stopCaptureProducer();
  captureGraph?.detach();
  syncCaptureGraphGlobals();
  if (closeGraph && captureGraph) {
    const graph = captureGraph;
    captureGraph = null;
    syncCaptureGraphGlobals();
    closeCaptureGraph(graph);
  }
  if (closeStandby) {
    standbyPreparationPending = false;
    captureGraphGeneration += 1;
    captureGraphPromise = null;
    const standby = captureStandbyGraph;
    captureStandbyGraph = null;
    closeCaptureGraph(standby);
  }
  if (restoreArmedSender && micSenderRoute === restoreArmedSender) {
    void reconcileMicInputPolicy();
  }
}

// The first getUserMedia otherwise launches the audio service on the connect path.
function prelaunchAudioService() {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass || !trackProcessorCaptureSupported()) return;
  if (
    nativeRows.size
    || captureActive
    || captureRequested
    || captureArmRequested
    || captureStreamMode !== "idle"
  ) return;
  const warn = (error) => console.warn("[audio service pre-launch failed]", error);
  try {
    new AudioContextClass().close().catch(warn);
  } catch (error) {
    warn(error);
  }
}


function releaseVoiceCaptureForEndedConversation({
  persist = true,
  releaseStandby = false,
  drain = false,
  hide,
} = {}) {
  // Two ways a turn can still be in hand here, and they end differently.
  //
  // `captureActive` means the gesture is *still being held*: nothing has
  // released it, cancelled it, or preserved it, and the conversation is ending
  // underneath an utterance the owner has not finished. Committing it would put
  // a sentence with no ending on the wire for the LLM to answer as though it
  // were whole — the auto-commit this app refuses by name. So it is preserved as
  // an unsent draft, exactly as the hidden-page path does one step earlier.
  //
  // A stopping turn means the gesture already ended on purpose and only the
  // producer's final `done` is outstanding. That turn is a message, and flushing
  // it is how it survives: waiting for the `done` loses it, because teardown
  // removes the producer's handler. Every stopping turn goes, oldest first, and
  // the accepted loss is each one's unflushed tail: under 2,048 samples (~128 ms)
  // from the worklet; from the track processor, the frames it still holds
  // unread to place the stop, which is its 100 ms margin plus however far its
  // worker lags.
  //
  // Before this split, `pagehide` under a live hold took the flush branch and
  // committed the partial. The hidden-page path only appeared correct because
  // `preserveAudioTurnAsUnsentDraft` had already cleared `captureActive`; a
  // `pagehide` that arrives without a preceding `visibilitychange` — a tab
  // closing, a navigation, WebKit entering its back/forward cache — did not.
  const stoppedTurnIds = stoppingTurns
    .filter((record) => record.kind === "turn")
    .map((record) => record.turnId);
  captureRequested = false;
  if (ledgerCapture(captureGraph)) retireNativeCapture({drain, hide});
  flushStoppingTurns({ persist: false, reconnect: false });
  if (captureActive) preserveAudioTurnAsUnsentDraft();
  // `pagehide` can overtake the hidden-page ACK wait after capture was already
  // reset. The complete outbox entry is therefore the authority here, not
  // whether the capture flag still happens to be set.
  const turnIds = [...stoppedTurnIds, audioTurnId].filter((turnId) => (
    audioTurnOutbox.get(turnId)?.messages.at(-1)?.phase === "end"
  ));
  if (persist) for (const turnId of turnIds) persistAudioTurn(turnId);
  bufferedTurnMode = null;
  heldTurnActive = false;
  teardownAudioCapture({ closeGraph: true, closeStandby: releaseStandby });
  return turnIds.at(-1) ?? null;
}

function clearHandsFreePreRoll() {
  handsFreePreRoll = [];
  handsFreePreRollSamples = 0;
}

function rememberHandsFreePreRoll(chunk) {
  handsFreePreRoll.push(chunk);
  handsFreePreRollSamples += chunk.length;
  while (handsFreePreRollSamples > AUDIO_TURN_PRE_ROLL_SAMPLES) {
    const oldest = handsFreePreRoll[0];
    const excess = handsFreePreRollSamples - AUDIO_TURN_PRE_ROLL_SAMPLES;
    if (oldest.length <= excess) {
      handsFreePreRoll.shift();
      handsFreePreRollSamples -= oldest.length;
    } else {
      handsFreePreRoll[0] = oldest.slice(excess);
      handsFreePreRollSamples -= excess;
    }
  }
}

// Every start opens a new run at once. While a turn is still stopping, the new
// run names it as `after`: the producer starts it where that turn ends, so the
// two neither overlap nor leave a gap between them.
// `at`: where the run starts in epoch ms, less the producer's margin; `after`:
// the run it must not overlap, which is still stopping or has just finished.
function startCaptureProducer() {
  if (captureGraph?.kind !== "worklet" || ledgerCapture(captureGraph)) return;
  captureRun = ++captureRunSequence;
  captureRunPressOwned = pushToTalk;
  captureGraph.post({cmd: "start", run: captureRun});
}

// `record` is what the stop's `done` completes: a stopping turn or pre-roll, or
// null for a run whose audio is not wanted any more.
function stopCaptureProducer(record = null) {
  if (captureGraph?.kind !== "worklet" || ledgerCapture(captureGraph)) return;
  const at = performance.timeOrigin + performance.now();
  if (record) {
    record.stopAt = at;
    record.watchdog = setTimeout(() => expireStoppingRun(record), CAPTURE_STOP_WATCHDOG_MS);
  }
  captureGraph.post({ cmd: "stop", run: captureRun, at });
  captureGraph.pendingStops.push(record);
}

function beginPreRoll() {
  if (ledgerCapture(captureGraph)) return;
  const stopping = (
    captureStreamMode === "pre-roll-stopping"
    || captureStreamMode === "turn-stopping"
  );
  if (
    bufferedTurnMode
    || (captureStreamMode !== "idle" && !stopping)
  ) return;
  if (captureUnavailable && captureGraph) return;
  if (!captureArmRequested) {
    captureArmRequested = true;
    micInputPolicyLease += 1;
  }
  // A stop still being placed does not hold this press back: the stopped run
  // keeps its own record, and this one starts now, where it ends.
  if (!captureGraph || !captureSource) {
    void reconcileMicInputPolicy();
    resumeAudioCaptureGraph();
    return;
  }
  // Record from the press itself. Pre-roll stays on this device, and the track
  // is held disabled until the live sender lets go (`applyMicMode`), so waiting
  // for that settle here would only lose the first words, never protect them.
  clearHandsFreePreRoll();
  // The track processor reaches a margin back before the press; never into a
  // press that was let go and discarded.
  const discarded = stoppingTurns.findLast((record) => record.kind === "pre-roll");
  captureStreamMode = "pre-roll";
  resumeAudioCaptureGraph();
  startCaptureProducer();
  void reconcileMicInputPolicy();
}

function startHandsFreePreRoll() {
  // Hands-free listens continuously because nothing else opens its turns. Under
  // push-to-talk the microphone stays off until the owner reaches for it, and
  // `armAudioTurnPreRoll` is the only thing that turns it on.
  if (pushToTalk) return;
  beginPreRoll();
}

// The finger has landed but the dock cannot yet say whether this is a tap or a
// press-and-hold — it has to wait to find out, and the owner is already
// speaking. Record through that wait so the turn it becomes can start from the
// first word rather than from whatever was left of it. Nothing is sent for a
// touch that never becomes a turn; `disarmAudioTurnPreRoll` throws it away.
function armAudioTurnPreRoll() {
  if (!pushToTalk) return; // hands-free is already listening; leave it alone
  pushCaptureOwned = true;
  beginPreRoll();
}

function pressCaptureOutstanding() {
  return (
    stoppingTurns.some((record) => record.pressOwned)
    || (captureStreamMode !== "idle" && captureRunPressOwned)
  );
}

function releasePushCaptureOwnershipIfIdle() {
  if (
    !pushCaptureOwned
    || (pushToTalk && captureArmRequested)
    || captureActive
    || bufferedTurnMode !== null
    || pressCaptureOutstanding()
  ) return false;
  pushCaptureOwned = false;
  micInputPolicyLease += 1;
  return true;
}

function disarmAudioTurnPreRoll() {
  if (!pushToTalk) return;
  if (captureArmRequested) micInputPolicyLease += 1;
  captureArmRequested = false;
  releasePushCaptureOwnershipIfIdle();
  applyMicMode();
  if (captureStreamMode === "pre-roll") stopHandsFreePreRoll();
  void reconcileMicInputPolicy();
  if (standbyPreparationPending) prepareStandbyWhenQuiet();
}

// A push-to-talk gesture that ended before its turn opened leaves its pre-roll
// with no owner; hands-free keeps listening by design.
function stopUnclaimedPreRoll() {
  if (pushToTalk && captureStreamMode === "pre-roll") stopHandsFreePreRoll();
}

function stopHandsFreePreRoll() {
  clearHandsFreePreRoll();
  if (captureStreamMode !== "pre-roll") return;
  captureStreamMode = "pre-roll-stopping";
  if (!captureGraph) return;
  // What it still holds is dropped, not seeded into the next turn.
  const record = {
    kind: "pre-roll",
    run: captureRun,
    pressOwned: captureRunPressOwned,
    stopAt: null,
    watchdog: null,
    done: false,
  };
  stoppingTurns.push(record);
  stopCaptureProducer(record);
}

// Begin buffering an utterance. On a cold start the worklet's module may
// still be loading; the request is remembered and honoured by setupAudioCapture.
async function startAudioTurnCapture(mode, policyLease = micInputPolicyLease) {
  if (captureArmRequested) {
    captureArmRequested = false;
    micInputPolicyLease += 1;
    policyLease = micInputPolicyLease;
  }
  if (!captureGraph || !captureSource) {
    captureRequested = true;
    resumeAudioCaptureGraph();
    return;
  }
  const graph = captureGraph;
  const policy = await reconcileMicInputPolicy();
  if (
    policy !== "ready"
    || policyLease !== micInputPolicyLease
    || bufferedTurnMode !== mode
    || captureGraph !== graph
  ) return;
  if (captureContext) await captureContext.resume().catch(() => {});
  if (
    policyLease !== micInputPolicyLease
    || bufferedTurnMode !== mode
    || captureGraph !== graph
    || !micInputPolicyReady()
  ) return;
  // A turn still stopping keeps its own record and goes on the wire at its own
  // `done`; nothing of it is flushed early or handed to this one.
  if (
    captureActive
    && captureStreamMode === "turn"
    && captureTurnPolicyLease === policyLease
  ) return;
  if (
    !audioTurnAdmissionReserved
    || audioTurnStorageFull()
  ) {
    audioTurnAdmissionReserved = false;
    captureRequested = false;
    bufferedTurnMode = null;
    heldTurnActive = false;
    voiceInputRequested = false;
    applyMicMode();
    disarmAudioTurnPreRoll();
    showAudioTurnStorageFullNotice();
    Turn.reset();
    return;
  }
  audioTurnAdmissionReserved = false;
  // A pre-roll exists only where the owner meant one to: hands-free listens by
  // design, and push-to-talk listens from the moment the button was touched. So
  // whichever mode this turn is, a running pre-roll belongs to it: it opens the
  // turn and keeps recording into it. A stopped pre-roll is a touch that was
  // given up, and what it held is dropped; this turn opens its own run.
  const alreadyRunning = captureStreamMode === "pre-roll";
  capturedChunks = alreadyRunning ? handsFreePreRoll : [];
  clearHandsFreePreRoll();
  captureCancelled = false;
  captureActive = true;
  captureTurnPolicyLease = policyLease;
  captureStreamMode = "turn";
  audioTurnSeq = 0;
  // Behind a turn still stopping, this one's messages wait for that turn's `end`.
  audioTurnHeldMessages = newestStoppingTurn() ? [] : null;
  // A fresh id the whole turn — begin, chunks, end — travels under, so the
  // server can confirm it and dedupe a resend, and the client can hold it until
  // then. Registered before the first message so every one of them is retained.
  audioTurnId = newAudioTurnId();
  if (mode === "hands-free") handsFreeTurns.add(audioTurnId);
  audioTurnOutbox.set(audioTurnId, {
    turnId: audioTurnId,
    messages: [],
    ownershipToken: conversationOwnershipToken,
    sessionId: openSessionId,
    viewGeneration: conversationViewGeneration,
    pendingBubble: null,
    deliveryTimer: null,
    ackTimer: null,
    resolutionTimer: null,
    undelivered: false,
    ackChannel: null,
    createdAt: Date.now(),
    createdOrder: performance.timeOrigin + performance.now(),
  });
  scheduleAudioTurnPartialPersistence(audioTurnId);
  if (!alreadyRunning) startCaptureProducer();
  sendAudioTurn(currentAudioTurn, {
    type: "audio_turn", phase: "begin", seq: audioTurnSeq++, rate: AUDIO_TURN_RATE,
    capture_mode: mode === "hands-free" ? "hands_free" : "manual",
  });
}

// The turn ended normally: stop capturing and let the worklet's final flush
// (its `done`) put the buffered turn on the wire.
// Returns whether this turn ever captured a thing. A buffered gesture released
// before the worklet came up never did — there is no capture source until then —
// so it has no audio to stop, no chunks to flush, and nothing to hold. The caller
// needs to know that, because a turn that recorded nothing must not simply end:
// the owner still spoke, and silence here is the turn vanishing.
function finishAudioTurnCapture() {
  captureRequested = false;
  if (captureArmRequested) micInputPolicyLease += 1;
  captureArmRequested = false;
  if (!captureActive) {
    stopUnclaimedPreRoll();
    return false;
  }
  stopAudioTurnPartialPersistence();
  captureActive = false;
  captureStreamMode = "turn-stopping";
  if (!captureGraph) {
    flushAudioTurn(currentAudioTurn);
    return true;
  }
  // The stopping turn takes its state with it, so the next gesture starts clean
  // and cannot touch it: not its id, its chunks, nor its place on the wire.
  const record = {
    kind: "turn",
    turnId: audioTurnId,
    seq: audioTurnSeq,
    chunks: capturedChunks,
    cancelled: captureCancelled,
    run: captureRun,
    pressOwned: captureRunPressOwned,
    stopAt: null,
    watchdog: null,
    reopenLive: false,
    heldMessages: audioTurnHeldMessages,
    done: false,
  };
  stoppingTurns.push(record);
  stopCaptureProducer(record);
  audioTurnId = null;
  audioTurnSeq = 0;
  capturedChunks = [];
  captureCancelled = false;
  audioTurnHeldMessages = null;
  return true;
}

// The gesture was abandoned. Stop, but send no audio — only the `end` that
// closes the framing, so a cancelled turn leaves nothing behind.
function cancelAudioTurnCapture() {
  captureRequested = false;
  if (captureArmRequested) micInputPolicyLease += 1;
  captureArmRequested = false;
  stopAudioTurnPartialPersistence();
  if (!captureActive) {
    capturedChunks = [];
    stopUnclaimedPreRoll();
    if (audioTurnOutbox.has(audioTurnId)) discardAudioTurn(audioTurnId);
    return;
  }
  captureCancelled = true;
  discardAudioTurn(audioTurnId);
  finishAudioTurnCapture();
}

/* The page context ended while I was still speaking.
 *
 * Neither of the other two answers fits. Discarding it throws away words that
 * were said on purpose; committing it sends a sentence that has no ending, and
 * the server cannot ack an utterance I have not finished — so an upload here
 * would be the auto-commit this exists to refuse, and the LLM would answer a
 * fragment as though it were a whole thought. So the recording is kept, out of
 * the outbox and in the draft store, and the framing is left open: nothing goes
 * on the wire until the owner asks for it.
 *
 * The producer's unflushed tail (see `releaseVoiceCaptureForEndedConversation`)
 * is the same accepted loss as every other release that cannot wait for its `done`.
 * Returns the preserved record, or null when the gesture recorded nothing at all.
 */
function preserveAudioTurnAsUnsentDraft({ captureUnconfirmed = false } = {}) {
  captureRequested = false;
  stopAudioTurnPartialPersistence();
  // Older turns that already ended are messages: on the wire first, as they are.
  flushStoppingTurns({ reconnect: false });
  const turnId = audioTurnId;
  const entry = audioTurnOutbox.get(turnId);
  const wasCapturing = captureActive;
  const chunks = capturedChunks;
  capturedChunks = [];
  captureActive = false;
  captureCancelled = false;
  audioTurnHeldMessages = null;
  // Idle rather than stopping: a stop that is waited for flushes the turn to the
  // wire, and this turn is not going there. Told to stop anyway so it stops
  // recording, and its `done` finds a mode no turn belongs to and ends there.
  captureStreamMode = "idle";
  if (wasCapturing) stopCaptureProducer();
  const pcm = wasCapturing ? concatenatePcmChunks(chunks) : new Int16Array(0);
  // Out of the outbox first, and completely: the queue, the resend the next
  // channel would carry, the deadline waiting on an ack, and the bubble that
  // promises delivery all live there, and none of them apply to a draft.
  discardAudioTurn(turnId, { persist: !pcm.length });
  return keepAudioTurnDraft({ ...draftSource(turnId, entry, [pcm]), captureUnconfirmed });
}

// What a draft is made of, read from the outbox entry before it is discarded.
function draftSource(turnId, entry, chunks) {
  return {
    turnId,
    createdAt: entry?.createdAt ?? Date.now(),
    ownershipToken: entry?.ownershipToken ?? null,
    sessionId: entry?.sessionId ?? null,
    chunks,
  };
}

// Keeps a turn as an unsent draft. Called after its outbox entry was discarded,
// which deletes both stored copies of this id; per-turn queueing runs them in
// that order, so the draft is what remains.
function keepAudioTurnDraft(
  { turnId, createdAt, ownershipToken, sessionId, chunks, captureUnconfirmed = false },
  { visible = true } = {},
) {
  const pcm = concatenatePcmChunks(chunks);
  // A gesture that began and ended before the worklet loaded recorded nothing,
  // so there is no partial to preserve. It is not a failure either: the page
  // going away is not the owner's message failing to record, and reporting one
  // would be a spurious failure on the way out of the app.
  if (!pcm.length) return null;
  const record = {
    turn_id: turnId,
    createdAt,
    rate: AUDIO_TURN_RATE,
    ownership_token: ownershipToken,
    session_id: sessionId,
    pcm,
  };
  if (captureUnconfirmed) record.capture_unconfirmed = true;
  void writeAudioTurnDraft(record);
  if (visible) rememberUnsentAudioTurnDraft(record);
  return record;
}

/* Puts one turn on the wire: its chunks, then its `end`. `turn` is a stopping
 * record or `currentAudioTurn`. A cancelled turn sends no audio, only the `end`
 * that closes its framing, or nothing at all if its `begin` never left. `reopen`
 * is the `done` path: the mic comes back once this turn is on the wire, unless a
 * newer turn is recording.
 */
function flushAudioTurn(
  turn,
  { persist = true, reconnect = true, reopen = false } = {},
) {
  if (turn === currentAudioTurn) stopAudioTurnPartialPersistence();
  const cancelled = turn.cancelled;
  if (!cancelled && !turn.chunks.some(chunk => chunk.length)) {
    keepUncertainCapture(turn, { reopen });
    return;
  }
  turn.cancelled = false;
  const chunks = turn.chunks;
  turn.chunks = [];
  // An abandoned gesture is not a message to hold: drop it from the outbox so a
  // reconnect never resends a turn the owner cancelled.
  if (cancelled) {
    discardAudioTurn(turn.turnId);
    if (turn.heldMessages) {
      turn.heldMessages = null;
      return;
    }
  } else {
    // The oldest turn now: what it held behind an older `end` goes first.
    if (turn !== currentAudioTurn || !newestStoppingTurn()) releaseHeldMessages(turn);
    const pcm = concatenatePcmChunks(chunks);
    for (let i = 0; i < pcm.length; i += AUDIO_TURN_CHUNK_SAMPLES) {
      const window = pcm.subarray(i, Math.min(i + AUDIO_TURN_CHUNK_SAMPLES, pcm.length));
      sendAudioTurn(turn, {
        type: "audio_turn",
        phase: "chunk",
        seq: turn.seq++,
        rate: AUDIO_TURN_RATE,
        pcm: pcmToBase64(window),
      });
    }
  }
  sendAudioTurn(turn, { type: "audio_turn", phase: "end", seq: turn.seq++, rate: AUDIO_TURN_RATE });
  if (!cancelled) {
    holdPendingAudioTurn(
      turn.turnId,
      reconnect && (!channel || channel.readyState !== "open"),
      { persist },
    );
  }
  // The buffered turn is on the wire before the mic comes back: the server
  // replays it as a burst, and live frames re-attached earlier interleave with
  // it into one VAD stream and chop its speech.
  if (reopen) reopenLiveAfterCapture(turn);
}

function reopenLiveAfterCapture(turn) {
  if (turn.reopenLive) {
    turn.reopenLive = false;
    if (bufferedTurnMode === null) {
      micInputPolicyLease += 1;
      setLiveInputEnabled(true);
    }
  }
}

/* Visible until confirmed — the voice twin of queueMessage.
 *
 * Every completed turn gets a waiting bubble until its terminal ACK. A turn
 * without a channel also starts recovery.
 */
function holdPendingAudioTurn(turnId, needsConnection, { persist = true } = {}) {
  const entry = audioTurnOutbox.get(turnId);
  if (!entry) return;
  // Drawn first, so the record keeps the instant its promise began.
  ensurePendingAudioTurnBubble(entry);
  if (persist) persistAudioTurn(turnId);
  if (!needsConnection) return;
  connectUnlessChannelIsOpening();
  clearTimeout(entry.deliveryTimer);
  entry.deliveryTimer = setTimeout(() => {
    entry.deliveryTimer = null;
    if (
      audioTurnOutbox.get(turnId) !== entry
      || (!entry.ledger && !queuedAudioTurns.some((message) => message.turn_id === turnId))
    ) return;
    if (belongsElsewhere(entry)) return;
    const words = entry.pendingBubble?.querySelector(".voice-status-text");
    if (words) words.textContent = I18n.t("voiceMessageWaiting");
    telemetry.enqueue({ name: "audio_turn_undelivered", outcome: "timeout" });
  }, AUDIO_TURN_DELIVERY_BUDGET_MS);
}

// Another conversation's recording is offered by its card, not drawn here.
function belongsElsewhere(entry) {
  if (!entry.ledger || !entry.sessionId) return false;
  if (entry.sessionId === openSessionId) return false;
  if (openSessionId === null && entry.ownershipToken === conversationOwnershipToken) return false;
  return true;
}

function ensurePendingAudioTurnBubble(entry) {
  if (entry.pendingBubble?.isConnected) {
    startPendingClock(entry);
    armAudioTurnRetry(entry);
    return;
  }
  if (belongsElsewhere(entry)) return;
  // A turn this already gave up on does not go back to promising. Every caller
  // here is putting the outbox back on screen — a transcript re-render, a
  // rehydration, a reconnect — and for a settled turn the thing to put back is
  // the note it settled into, not the "sending…" it stopped being true.
  if (entry.undelivered) {
    entry.pendingBubble = drawUndeliveredAudioTurn(entry);
    return;
  }
  startPendingClock(entry);
  const bubble = addMessage("user", I18n.t("voiceMessageSending"), null);
  setVoiceStatus(bubble, "voiceMessageSending");
  bubble.dataset.voicePending = "true";
  bubble.dataset.clientTurnId = entry.turnId;
  entry.pendingBubble = bubble;
  armAudioTurnRetry(entry);
}

/* A waiting message is looked at again AUDIO_TURN_PENDING_RESOLUTION_BUDGET_MS
 * after it was first drawn, and every AUDIO_TURN_RETRY_MS after that. Idempotent,
 * because the callers above re-render bubbles freely.
 */
function armAudioTurnRetry(
  entry, wait = Math.max(0, AUDIO_TURN_PENDING_RESOLUTION_BUDGET_MS - pendingAgeMs(entry.pendingSince)),
) {
  if (entry.resolutionTimer !== null) return;
  const look = () => {
    entry.resolutionTimer = null;
    if (audioTurnOutbox.get(entry.turnId) !== entry) return;
    const draining = audioTurnDrainWaitMs(entry);
    if (draining > 0) entry.resolutionTimer = setTimeout(look, draining);
    // Sent and inside its ack deadline: that deadline is the one looking.
    else if (entry.ackTimer !== null) entry.resolutionTimer = setTimeout(look, AUDIO_TURN_RETRY_MS);
    else tryAudioTurnAgain(entry);
  };
  entry.resolutionTimer = setTimeout(look, wait);
}

/* Everything the app can do for a message nobody confirmed, one thing at a time. With no
 * channel the outbox posts it. On an open one it goes again; a connection silent about it
 * twice is replaced, soon and once more when the server had the time to repair itself. When
 * that one is silent too, or the server still refuses it by then, nothing is left and the
 * owner is told; of a connection being repaired the banner speaks. A message told of is
 * still tried, less often. */
function tryAudioTurnAgain(entry) {
  const told = entry.undelivered;
  if (told && entry.resolutionTimer !== null) return;
  if (!told && !Reconnect.recovering) {
    const silent = isActiveChannel() && entry.triedOn === channel && !entry.refused;
    const connectedAt = performance.now() - (Date.now() - peerConnectedAt.get(pc));
    if (Reconnect.gaveUp((silent ? connectedAt : entry.triedAt) - entry.pendingSince)) {
      settleUndeliveredAudioTurn(entry.turnId);
      return;
    }
    if (silent && !replyPlaying
        && (!(connectedAt > entry.pendingSince) || Reconnect.gaveUp(pendingAgeMs(entry.pendingSince)))) {
      armAudioTurnRetry(entry, AUDIO_TURN_RETRY_MS);
      replaceConnection();
      return;
    }
  }
  entry.tries = (entry.tries ?? 0) + 1;
  entry.triedOn = channel;
  entry.triedAt = performance.now();
  entry.refused = false;
  armAudioTurnRetry(entry, told
    ? Reconnect.delayAfter(entry.tries, Reconnect.TOLD_DELAYS_MS) : AUDIO_TURN_RETRY_MS);
  sendAudioTurnAgain(entry);
}

function sendAudioTurnAgain(entry) {
  const { turnId } = entry;
  if (!isActiveChannel()) {
    entry.postOwed = true;
    renderKeptPublications();
  } else if (entry.ledger) {
    captureRuntime.letOthersPass(turnId);
    captureRuntime.retry(turnId, entry.undelivered);
    renderKeptPublications();
  } else if (!queuedAudioTurns.some((message) => message.turn_id === turnId)) {
    queuedAudioTurns.push(...entry.messages);
    flushQueuedAudioTurns();
  }
}

// The server would not have this one now: it is starting, its storage is busy, or only a
// part arrived. The page holds all of it, so it goes again by itself, soon and then less often.
function sendAudioTurnLater(turnId) {
  const entry = audioTurnOutbox.get(turnId);
  if (!entry || entry.undelivered) return;
  entry.refused = true;
  clearAudioTurnResolutionBudget(entry);
  armAudioTurnRetry(entry, Reconnect.delayAfter(entry.tries ?? 0, Reconnect.MESSAGE_DELAYS_MS));
}

function clearAudioTurnResolutionBudget(entry) {
  if (entry.resolutionTimer !== null) clearTimeout(entry.resolutionTimer);
  entry.resolutionTimer = null;
}

/* What the app owes when it has run out of ways to finish a turn.
 *
 * Terminal the way a rejection is — the bubble stops claiming to be in flight —
 * but not final the way a rejection is, because nothing was wrong with this
 * recording and nothing about it needs redoing. The audio stays in the outbox
 * and stays persisted, so the next channel to open carries it like any other
 * unacked turn, and the owner can ask for that channel now with the button in
 * the bubble. That is the reason this is a different settlement from
 * `settleRejectedAudioTurn` rather than a call into it.
 *
 * Two notes, because there are two truths to tell. A turn the server never
 * received did not reach me; one it received and never acknowledged did, and
 * saying "this never reached me" about a message I heard would be a worse lie
 * than the placeholder this replaces.
 */
function settleUndeliveredAudioTurn(turnId) {
  const entry = audioTurnOutbox.get(turnId);
  if (!entry || entry.undelivered) return;
  clearAudioTurnTimers(entry);
  entry.undelivered = true;
  entry.pendingBubble?.remove();
  entry.pendingBubble = null;
  if (entry.ledger) captureRuntime.expire(turnId);
  // Settled where it is stored; its own conversation draws it on return.
  if (belongsElsewhere(entry)) {
    telemetry.enqueue({ name: "audio_turn_undelivered", outcome: "failed" });
    return;
  }
  entry.pendingBubble = drawUndeliveredAudioTurn(entry);
  entry.tries = 0;
  armAudioTurnRetry(entry, Reconnect.delayAfter(0, Reconnect.TOLD_DELAYS_MS));
  // The bubble says it and carries the one button; the dock stops waiting.
  const { SENDING, RECEIVED, TRANSCRIBING, ANSWERING } = Turn.STATES;
  if ([SENDING, RECEIVED, TRANSCRIBING, ANSWERING].includes(Turn.state)) Turn.reset();
  // `failed` is the terminal outcome the boundary already accepts for this
  // event; inventing a field for whether the server had heard the turn would be
  // refused at the schema.
  telemetry.enqueue({ name: "audio_turn_undelivered", outcome: "failed" });
}

function drawUndeliveredAudioTurn(entry) {
  const bubble = addMessage(
    "user",
    I18n.t(entry.received ? "voiceMessageNotAnswered" : "voiceMessageNotDelivered"),
    null,
  );
  bubble.dataset.voiceUndelivered = "true";
  bubble.dataset.clientTurnId = entry.turnId;
  const retry = document.createElement("button");
  retry.type = "button";
  retry.className = "voice-unsent-send";
  retry.dataset.voiceUndeliveredRetry = entry.turnId;
  retry.textContent = I18n.t("voiceMessageRetrySend");
  retry.addEventListener("click", () => { retryUndeliveredAudioTurn(entry.turnId); });
  bubble.appendChild(retry);
  const discard = document.createElement("button");
  discard.type = "button";
  discard.className = "voice-unsent-discard";
  discard.dataset.voiceUndeliveredDiscard = entry.turnId;
  discard.textContent = I18n.t("voiceMessageUnsentDiscard");
  discard.addEventListener("click", () => {
    void discardUndeliveredAudioTurn(entry.turnId);
  });
  bubble.appendChild(discard);
  return bubble;
}

async function discardUndeliveredAudioTurn(turnId) {
  const entry = audioTurnOutbox.get(turnId);
  if (!entry?.undelivered || entry.discarding) return;
  entry.discarding = true;
  const bubble = entry.pendingBubble;
  const buttons = bubble?.querySelectorAll("button") || [];
  for (const button of buttons) button.disabled = true;
  const deleted = entry.ledger ? await captureRuntime.discardPublication(turnId, entry.sessionId)
    : await deletePersistedAudioTurn(turnId);
  if (deleted) {
    if (stagedRecordingSegments.has(turnId)) discardStagedSegments(turnId, entry.sessionId);
    if (audioTurnOutbox.get(turnId) === entry) {
      discardAudioTurn(turnId, { persist: false });
    }
    return;
  }
  if (audioTurnOutbox.get(turnId) !== entry) return;
  entry.discarding = false;
  for (const button of buttons) button.disabled = false;
  const error = document.createElement("p");
  error.dataset.voiceUndeliveredDiscardError = "true";
  error.textContent = I18n.t("voiceMessageUnsentDiscardFailed");
  bubble?.appendChild(error);
}

/* The owner asking for the connection this turn never got.
 *
 * The turn itself needs nothing done to it — it is still whole in the outbox and
 * still persisted — so this only puts it back into the waiting state and asks
 * for a channel. `requeueOutboxForNewChannel` carries it the moment one opens,
 * which is the same path a reconnect has always taken; a turn retried by hand is
 * not a special kind of turn.
 */
function retryUndeliveredAudioTurn(turnId) {
  const entry = audioTurnOutbox.get(turnId);
  if (!entry) return;
  entry.pendingSince = null;
  entry.pendingSinceWallMs = null;
  waitForAudioTurnAgain(entry);
  // Persisted again: the retry is a new promise, which a reload must keep.
  const activeNative = entry.ledger && isActiveChannel() && channel?.readyState === "open";
  holdPendingAudioTurn(turnId, !activeNative);
}

// Back to dots: the turn is on its way again.
function waitForAudioTurnAgain(entry) {
  entry.undelivered = false;
  entry.tries = 0;
  entry.triedOn = null;
  entry.pendingBubble?.remove();
  entry.pendingBubble = null;
  if (entry.ledger) captureRuntime.retry(entry.turnId, true);
}

// The server has this turn whole. Stop the countdown that would send it all
// over again — the only reason to resend was not knowing — and say so on the
// bubble. The turn stays in the outbox: a channel that dies before the turn is
// settled still owes it, and `requeueOutboxForNewChannel` still carries it.
function noteAudioTurnReceived(turnId) {
  const entry = audioTurnOutbox.get(turnId);
  if (!entry) return;
  clearAudioTurnAckDeadline(entry);
  entry.received = true;
  if (entry.pendingBubble?.isConnected && !entry.undelivered) {
    setVoiceStatus(entry.pendingBubble, "voiceMessageHeard");
  }
}

function clearAudioTurnAckDeadline(entry) {
  if (entry.ackTimer !== null) clearTimeout(entry.ackTimer);
  entry.ackTimer = null;
}

function waitForAudioTurnAcknowledgement(turnId, sentChannel, timeout = AUDIO_TURN_ACK_DEADLINE_MS) {
  const entry = audioTurnOutbox.get(turnId);
  if (!entry) return Promise.resolve(true);
  if (!sentChannel || sentChannel.readyState !== "open") {
    return Promise.resolve(false);
  }
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      if (entry.lifecycleAckWaiter?.timer !== timer) return;
      entry.lifecycleAckWaiter = null;
      resolve(false);
    }, timeout);
    entry.lifecycleAckWaiter = { channel: sentChannel, timer, resolve };
  });
}

function settleAudioTurnAcknowledgementWaiter(entry, acknowledged) {
  const waiter = entry?.lifecycleAckWaiter;
  if (!waiter) return;
  clearTimeout(waiter.timer);
  entry.lifecycleAckWaiter = null;
  waiter.resolve(acknowledged);
}

function clearAudioTurnTimers(entry) {
  clearTimeout(entry.deliveryTimer);
  entry.deliveryTimer = null;
  clearAudioTurnAckDeadline(entry);
  clearAudioTurnResolutionBudget(entry);
}

function clearAudioTurnAckDeadlinesForChannel(dataChannel) {
  for (const entry of audioTurnOutbox.values()) {
    if (entry.lifecycleAckWaiter?.channel === dataChannel) {
      settleAudioTurnAcknowledgementWaiter(entry, false);
    }
    if (entry.ackChannel !== dataChannel) continue;
    clearAudioTurnAckDeadline(entry);
    entry.ackChannel = null;
  }
}

function removeQueuedAudioTurn(turnId) {
  for (let index = queuedAudioTurns.length - 1; index >= 0; index -= 1) {
    if (queuedAudioTurns[index].turn_id === turnId) queuedAudioTurns.splice(index, 1);
  }
}

function retireAudioTurnToRecovery(record) {
  const entry = audioTurnOutbox.get(record.turn_id);
  if (entry) {
    settleAudioTurnAcknowledgementWaiter(entry, false);
    clearAudioTurnTimers(entry);
    entry.pendingBubble?.remove();
    audioTurnOutbox.delete(record.turn_id);
  }
  removeQueuedAudioTurn(record.turn_id);
  rememberUnsentAudioTurnDraft(record);
}

function persistCompletedAudioTurnRecovery(record) {
  void queueAudioTurnStorage(record.turn_id, (database) => (
    runAudioTurnStorageTransaction(
      database,
      [AUDIO_TURN_OUTBOX_STORE, AUDIO_TURN_DRAFT_STORE],
      "readwrite",
      (transaction) => {
        transaction.objectStore(AUDIO_TURN_DRAFT_STORE).put(record);
        transaction.objectStore(AUDIO_TURN_OUTBOX_STORE).delete(record.turn_id);
      },
    )
  ));
}

function retireIneligibleAudioTurns() {
  const candidates = [...audioTurnOutbox.values()].filter((entry) => (
    !entry.ledger && !entry.manualReplay && entry.messages.at(-1)?.phase === "end"
  ));
  const oldest = Date.now() - AUDIO_TURN_OUTBOX_MAX_AGE_MS;
  const retained = candidates
    .filter((entry) => entry.createdAt >= oldest)
    .sort((left, right) => (
      left.createdAt - right.createdAt
      || left.createdOrder - right.createdOrder
    ))
    .slice(-AUDIO_TURN_OUTBOX_MAX_TURNS);
  const keep = new Set(retained.map((entry) => entry.turnId));
  for (const entry of candidates) {
    if (keep.has(entry.turnId)) continue;
    const recovery = completedAudioTurnRecoveryRecord({
      turn_id: entry.turnId,
      created_at: entry.createdAt,
      created_order: entry.createdOrder,
      ownership_token: entry.ownershipToken,
      session_id: entry.sessionId,
      messages: entry.messages.map((message) => ({ ...message })),
    });
    persistCompletedAudioTurnRecovery(recovery);
    retireAudioTurnToRecovery(recovery);
  }
}

function discardAudioTurn(
  turnId,
  { persist = true, preservePendingBubble = false, keepFirstRender = false } = {},
) {
  const entry = audioTurnOutbox.get(turnId);
  const firstRender = keepFirstRender ? entry?.pendingSinceWallMs ?? null : null;
  if (entry) {
    settleAudioTurnAcknowledgementWaiter(entry, false);
    clearAudioTurnTimers(entry);
    if (!preservePendingBubble) entry.pendingBubble?.remove();
    audioTurnOutbox.delete(turnId);
  }
  forgetUnsentAudioTurnDraft(turnId);
  removeQueuedAudioTurn(turnId);
  if (persist) deletePersistedAudioTurn(turnId, firstRender);
  clearAudioTurnStorageFullNotice();
}

// Only durable acceptance settles the owner-visible promise and releases PCM.
// Accepted but not yet resolved, a turn keeps its first render (`keepFirstRender`).
function settleAcceptedAudioTurn(turnId, { keepFirstRender = false } = {}) {
  captureRuntime?.settleLegacy(turnId);
  settleAudioTurnAcknowledgementWaiter(audioTurnOutbox.get(turnId), true);
  discardAudioTurn(turnId, { keepFirstRender });
}

function settleDurablyAcceptedAudioTurn(turnId, sessionId) {
  captureRuntime?.settleLegacy(turnId);
  serverHeldAudioTurns.add(turnId);
  const entry = audioTurnOutbox.get(turnId);
  settleAudioTurnAcknowledgementWaiter(entry, true);
  if (entry) {
    // The first durable ACK materializes a new conversation's server identity.
    // Never replace a non-null id: a late ACK from an old view stays old.
    if (
      sessionId
      && !openSessionId
      && entry.ownershipToken === conversationOwnershipToken
    ) setOpenSession(sessionId);
    const bubble = entry.pendingBubble;
    const pending = {
      bubble,
      sessionId: sessionId || openSessionId,
      statusTimer: null,
      pendingSince: entry.pendingSince ?? performance.now(),
    };
    if (bubble) {
      delete bubble.dataset.voiceUndelivered;
      delete bubble.dataset.voiceUnheard;
      setVoiceStatus(bubble, "voiceMessageTranscribing");
      bubble.dataset.voicePending = "true";
      bubble.dataset.voiceTranscribing = "true";
    }
    pendingDurableAudioTurns.set(turnId, pending);
    scheduleDurableVoiceResolution(turnId, pending);
    entry.pendingBubble = null;
  }
  // Released, its recording; kept, the instant its owner began to wait.
  discardAudioTurn(turnId, { preservePendingBubble: true, keepFirstRender: true });
}


// The open session and each read's view generation fence it (the pending map
// only against a replaced entry): leaving pauses it, reopening resumes it.
function scheduleDurableVoiceReconciliation(turnId, pending) {
  if (
    pendingDurableAudioTurns.get(turnId) !== pending
    || pending.status || pending.statusReading || pending.statusTimer !== null
    || !pending.sessionId || pending.sessionId !== openSessionId
  ) return;
  pending.statusTimer = setTimeout(() => {
    pending.statusTimer = null;
    if (
      pendingDurableAudioTurns.get(turnId) !== pending || pending.status
      || pending.sessionId !== openSessionId
    ) return;
    void refreshDurableVoiceStatus(turnId);
  }, Math.min(DURABLE_VOICE_RECONCILE_MAX_MS, DURABLE_VOICE_RECONCILE_INTERVAL_MS * 2 ** (pending.misses ?? 0)));
}

/* Asks the server where an accepted turn stands, and shows what it says.
 *
 * While it asks, the bubble says the turn is still being worked on, unless its owner
 * was already told otherwise: only their own retry (`requested`), or the server saying
 * that it is working on it, takes that back.
 */
async function refreshDurableVoiceStatus(turnId, { requested = false } = {}) {
  const pending = pendingDurableAudioTurns.get(turnId);
  if (!pending || pending.status || pending.statusReading) return;
  if (pending.bubble?.isConnected) pending.sessionId ??= openSessionId;
  if (!pending.sessionId) {
    // Nothing says yet which conversation it opened, so there is nobody to ask.
    pending.readAt = performance.now();
    noteDurableVoiceMiss(turnId, pending);
    pending.statusTimer = setTimeout(() => {
      pending.statusTimer = null;
      void refreshDurableVoiceStatus(turnId);
    }, DURABLE_VOICE_RECONCILE_MAX_MS);
    return;
  }
  const requestedSessionId = pending.sessionId;
  if (openSessionId !== requestedSessionId) return;
  // Recovery can read the status before the notice is drawn.
  durableVoiceStatusReads.add(turnId);
  pending.statusReading = true;
  pending.readAt = performance.now();
  if (requested) {
    pending.misses = 0;
    pending.toldAt = null;
    pending.processingReportedAt = pending.readAt;
  }
  clearTimeout(pending.statusTimer);
  pending.statusTimer = null;
  if (
    pending.bubble?.isConnected
    && (requested || (!voiceReplyShown(turnId) && !pending.bubble.dataset.voiceRetryable))
  ) {
    setVoiceStatus(pending.bubble, "voiceMessageStillProcessing");
    delete pending.bubble.dataset.voiceRetryable;
    pending.bubble.dataset.voiceProcessing = "true";
  }
  const controller = new AbortController();
  const requestedOpenSessionId = openSessionId;
  const requestedViewGeneration = conversationViewGeneration;
  let timeoutId = null;
  const timeout = new Promise((_, reject) => {
    timeoutId = setTimeout(() => {
      controller.abort();
      reject(new DOMException("Voice status timed out", "TimeoutError"));
    }, DURABLE_VOICE_STATUS_TIMEOUT_MS);
  });
  try {
    const detail = await Promise.race([
      readConversationChanges(pending.sessionId, { signal: controller.signal, intakes: [turnId] }),
      timeout,
    ]);
    if (
      conversationViewGeneration !== requestedViewGeneration
      || openSessionId !== requestedOpenSessionId
      || openSessionId !== requestedSessionId
      || pendingDurableAudioTurns.get(turnId) !== pending
      || pending.status
    ) return;
    // While anything here is still being worked on, a reply without its audio
    // is one the live channel still owes, voice included (AC-4): bare text now
    // would be a message without its playback control.
    const inProgress = (detail.voice_intakes || []).some(
      (intake) => intake?.status === "processing",
    );
    const processing = (detail.voice_intakes || []).some(
      (intake) => intake?.turn_id === turnId && intake.status === "processing",
    );
    if (processing) pending.processingReportedAt = performance.now();
    reconcileCanonicalVoiceTurns((detail.turns || []).filter(
      (turn) => !inProgress || turn?.role !== "assistant" || spokenTurnAudio(turn),
    ));
    reconcileDurableVoiceIntakeHistory(detail.voice_intakes || []);
    // Still being worked on: its answer is still coming, however long it takes.
    if (processing) waitForDurableVoiceAgain(turnId, pending);
    else if (pendingDurableAudioTurns.get(turnId) === pending) noteDurableVoiceMiss(turnId, pending);
  } catch (_) {
    if (
      conversationViewGeneration === requestedViewGeneration
      && openSessionId === requestedOpenSessionId
      && openSessionId === requestedSessionId
      && pendingDurableAudioTurns.get(turnId) === pending
    ) noteDurableVoiceMiss(turnId, pending);
  } finally {
    clearTimeout(timeoutId);
    pending.statusReading = false;
    if (openSessionId === requestedSessionId) scheduleDurableVoiceReconciliation(turnId, pending);
  }
}

function voiceReplyShown(turnId) {
  return chat.querySelector(`.msg.assistant[data-reply-to-voice~="${CSS.escape(turnId)}"]`);
}

function markVoiceReplyShown(bubble, turnIds) {
  if (!Array.isArray(turnIds) || !turnIds.length) return;
  const answered = [...new Set([
    ...(bubble.dataset.replyToVoice || "").split(" ").filter(Boolean), ...turnIds,
  ])];
  bubble.dataset.replyToVoice = answered.join(" ");
  for (const turnId of turnIds) {
    clearDurableVoiceNotice(turnId);
    forgetAudioTurnFirstRender(turnId);
  }
  const replyKey = bubble.dataset.turnId || bubble.dataset.liveTurnId;
  if (answered.length < 2 || !replyKey) return;
  const voices = answered.map((turnId) => chat.querySelector(
    `.msg.user[data-client-turn-id="${CSS.escape(turnId)}"]`,
  )).filter(Boolean);
  for (const voice of voices) voice.dataset.coveredByReply ||= replyKey;
  for (const voice of voices) if (voice.isConnected) coalesceVoiceTurns(voice);
}

function clearDurableVoiceNotice(turnId) {
  voiceNoticesDeferred.delete(turnId);
  const notice = durableVoiceNotices.get(turnId);
  if (!notice) return;
  durableVoiceNotices.delete(turnId);
  clearTimeout(notice.timer);
  notice.node?.remove();
  const bubble = pendingDurableAudioTurns.get(turnId)?.bubble;
  if (bubble?.dataset.voiceProcessing && bubble.dataset.voicePending) {
    delete bubble.dataset.voiceProcessing;
    setVoiceStatus(bubble, "voiceMessageTranscribing");
  }
}

function drawDurableVoiceNotice(turnId, bubble) {
  const notice = durableVoiceNotices.get(turnId);
  if (!notice?.shown || !bubble?.isConnected || bubble.dataset.voiceRetryable
      || bubble.dataset.voiceUnheard || notice.node?.parentElement === bubble) return;
  notice.node?.remove();
  if (bubble.dataset.voicePending) {
    bubble.replaceChildren();
    bubble.dataset.voiceProcessing = "true";
  }
  const node = document.createElement("div");
  node.className = "voice-processing-notice";
  setVoiceStatus(node, "voiceMessageStillProcessing");
  bubble.appendChild(node);
  notice.node = node;
}

function watchDurableVoiceReply(turnId, sessionId, pendingSince) {
  if (!sessionId || sessionId !== openSessionId || voiceReplyShown(turnId)) return;
  let notice = durableVoiceNotices.get(turnId);
  if (notice && pendingSince >= notice.pendingSince) return;
  if (!notice) {
    notice = { sessionId, pendingSince, timer: null, shown: false, node: null };
    durableVoiceNotices.set(turnId, notice);
    readForReplyWithoutChannel(turnId, sessionId, notice);
  }
  notice.pendingSince = pendingSince;
  if (notice.shown) return;
  clearTimeout(notice.timer);
  voiceNoticesDeferred.delete(turnId);
  const show = () => {
    notice.timer = null;
    // The owner is saying more: their reply is being held for it, not late. Its six
    // seconds start again once they stop.
    if (userSpeaking) {
      voiceNoticesDeferred.set(turnId, show);
      return;
    }
    notice.shown = true;
    const pending = pendingDurableAudioTurns.get(turnId);
    const bubble = chat.querySelector(`.msg.user[data-client-turn-id="${CSS.escape(turnId)}"]`)
      || pending?.bubble;
    drawDurableVoiceNotice(turnId, bubble);
    void requestDurableVoiceNoticeStatus(turnId, sessionId);
  };
  notice.timer = setTimeout(show, Math.max(0, VOICE_PROCESSING_NOTICE_MS - pendingAgeMs(pendingSince)));
}

async function requestDurableVoiceNoticeStatus(turnId, sessionId) {
  if (durableVoiceStatusReads.has(turnId)) return;
  durableVoiceStatusReads.add(turnId);
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), DURABLE_VOICE_STATUS_TIMEOUT_MS);
  try {
    // This early read cannot settle a turn, offer a retry or change a deadline.
    await readConversationChanges(sessionId, { signal: controller.signal, intakes: [turnId] });
  } catch (_) {
  } finally {
    clearTimeout(timeout);
  }
}

function durableVoiceHeldSince(acceptedAt, serverAgeMs) {
  const acceptedAtMs = typeof acceptedAt === "string" ? Date.parse(acceptedAt) : NaN;
  const heldFor = Number.isFinite(serverAgeMs) && serverAgeMs >= 0
    ? serverAgeMs
    : Number.isFinite(acceptedAtMs) ? Math.max(0, Date.now() - acceptedAtMs) : null;
  return heldFor == null ? null : performance.now() - heldFor;
}

/* When an accepted turn is first asked after, from its own clock (`pendingSince`).
 *
 * A turn this page drew carries its first render's instant, a reload's restored
 * turn included. History also says how long the server has held it, and the turn
 * keeps the EARLIER of the two, taken once and kept; one this page never drew (a
 * reload's server-held turn, another device's) has only the server's.
 */
function scheduleDurableVoiceResolution(
  turnId, pending, acceptedAt = null, serverAgeMs = null,
) {
  if (pending.statusTimer !== null || pending.status) return;
  const heldSince = durableVoiceHeldSince(acceptedAt, serverAgeMs);
  if (pending.pendingSince == null) {
    pending.pendingSince = heldSince ?? performance.now();
  } else if (heldSince != null) {
    pending.pendingSince = Math.min(pending.pendingSince, heldSince);
  }
  const elapsed = pendingAgeMs(pending.pendingSince);
  watchDurableVoiceReply(turnId, pending.sessionId, pending.pendingSince);
  // The read under way arranges the next one when it ends.
  if (pending.statusReading) return;
  const delay = Math.max(0, AUDIO_TURN_PENDING_RESOLUTION_BUDGET_MS - elapsed);
  pending.statusTimer = setTimeout(() => {
    pending.statusTimer = null;
    void refreshDurableVoiceStatus(turnId);
  }, delay);
}


function settleDurableAudioOutcome(turnId, sessionId, status, quiet = false) {
  const pending = pendingDurableAudioTurns.get(turnId);
  if (pending?.sessionId && sessionId && pending.sessionId !== sessionId) return;
  if (durableVoiceNotices.get(turnId)?.sessionId === sessionId) clearDurableVoiceNotice(turnId);
  if (status === "audio_failed") {
    if (sessionId && openSessionId && sessionId !== openSessionId) return;
    forgetAudioTurnFirstRender(turnId);
    const selector = `[data-voice-audio-failed="${CSS.escape(turnId)}"]`;
    if (!chat.querySelector(selector)) {
      const note = addMessage("assistant", I18n.t("voiceReplyAudioFailed"), null);
      note.dataset.voiceAudioFailed = turnId;
    }
    if (pending) {
      clearTimeout(pending.statusTimer);
      pending.bubble?.remove();
      pendingDurableAudioTurns.delete(turnId);
    }
    return;
  }
  const entry = pending ? null : audioTurnOutbox.get(turnId);
  if (!pending && !entry) return;
  const bubble = pending?.bubble || entry?.pendingBubble;
  // Nothing was said: the message just goes, with nothing to tell the owner.
  if (status === "unheard" && quiet) {
    forgetAudioTurnFirstRender(turnId);
    bubble?.remove();
    if (pending) {
      clearTimeout(pending.statusTimer);
      pendingDurableAudioTurns.delete(turnId);
    } else {
      entry.pendingBubble = null;
      settleAudioTurnAcknowledgementWaiter(entry, true);
      discardAudioTurn(turnId);
    }
    return;
  }
  if (bubble?.isConnected) {
    forgetAudioTurnFirstRender(turnId);
    bubble.textContent = I18n.t(
      status === "unheard" ? "voiceMessageUnheard" : "voiceMessageNotAnswered",
    );
    delete bubble.dataset.voicePending;
    delete bubble.dataset.voiceTranscribing;
    delete bubble.dataset.voiceUndelivered;
    delete bubble.dataset.voiceProcessing;
    delete bubble.dataset.voiceRetryable;
    bubble.dataset.voiceUnheard = "true";
    if (status === "unheard") dismissUnheardNote(bubble, turnId);
  }
  if (pending) {
    clearTimeout(pending.statusTimer);
    pending.status = status;
    return;
  }
  if (entry) {
    const bubble = entry.pendingBubble;
    entry.pendingBubble = null;
    settleAudioTurnAcknowledgementWaiter(entry, true);
    discardAudioTurn(turnId);
    if (bubble) {
      pendingDurableAudioTurns.set(turnId, {
        bubble, sessionId: sessionId || null,
        statusTimer: null, status,
      });
    }
  }
}


// Rejection is terminal too: the recording goes, but not silently. The waiting
// bubble becomes the note explaining why, and stays outlined — these are words
// about my message, not words I said, and a filled bubble would claim otherwise.
// What the server refused a turn for, in words the owner can act on. `empty`
// and `unheard` both mean nothing came through worth answering, which is the
// same thing to say twice; the other two are the owner's to fix, and each asks
// for something different. An unknown reason falls back to the oldest note
// rather than leaving the bubble silent — a server that grows a new reason
// before this file hears about it must still settle the message.
const AUDIO_TURN_REFUSAL_NOTES = {
  too_long: "voiceMessageTooLong",
  unsupported_rate: "voiceMessageUnsupportedRate",
};

function settleRejectedAudioTurn(turnId, reason, quiet = false) {
  if (reason === "incomplete" && audioTurnOutbox.has(turnId)) {
    noteAudioTurnReceived(turnId);
    sendAudioTurnLater(turnId);
    return;
  }
  captureRuntime?.settleLegacy(turnId);
  const entry = audioTurnOutbox.get(turnId);
  settleAudioTurnAcknowledgementWaiter(entry, true);
  if (quiet && !AUDIO_TURN_REFUSAL_NOTES[reason] && entry?.pendingBubble) {
    entry.pendingBubble.remove();
    entry.pendingBubble = null;
  }
  if (entry?.pendingBubble?.isConnected) {
    entry.pendingBubble.textContent = I18n.t(
      AUDIO_TURN_REFUSAL_NOTES[reason] || "voiceMessageUnheard",
    );
    delete entry.pendingBubble.dataset.voicePending;
    delete entry.pendingBubble.dataset.voiceUndelivered;
    entry.pendingBubble.dataset.voiceUnheard = "true";
    if (!AUDIO_TURN_REFUSAL_NOTES[reason]) dismissUnheardNote(entry.pendingBubble, turnId);
    entry.pendingBubble = null;
  }
  discardAudioTurn(turnId);
}

// "Nothing heard" is said once and then goes: it is not part of the conversation.
// One at a time: the next replaces it rather than piling up.
const UNHEARD_NOTE_MS = 6000;
let unheardNote = null;

function removeUnheardNote({bubble, turnId}) {
  if (!bubble.isConnected || bubble.dataset.voiceUnheard !== "true") return;
  bubble.remove();
  if (pendingDurableAudioTurns.get(turnId)?.bubble === bubble) pendingDurableAudioTurns.delete(turnId);
}

function dismissUnheardNote(bubble, turnId) {
  quietVoiceNotice(bubble);
  if (unheardNote && unheardNote.bubble !== bubble) removeUnheardNote(unheardNote);
  const note = unheardNote = {bubble, turnId};
  setTimeout(() => {
    removeUnheardNote(note);
    if (unheardNote === note) unheardNote = null;
  }, UNHEARD_NOTE_MS);
}

// While a turn's `end` is still in the channel's send buffer, or left it less than an ack
// deadline ago, the wait is the channel's speed, not a lost turn: how much longer to give it.
const AUDIO_TURN_DRAIN_POLL_MS = 1000;
function audioTurnDrainWaitMs(entry) {
  if (!entry.ledger) return 0;
  const now = performance.now();
  if (captureRuntime.draining(entry.turnId)) {
    entry.drainingAt = now;
    return AUDIO_TURN_DRAIN_POLL_MS;
  }
  return entry.drainingAt == null ? 0 : Math.max(0, entry.drainingAt + AUDIO_TURN_ACK_DEADLINE_MS - now);
}

function armAudioTurnAckDeadline(turnId, sentChannel, delay = null) {
  const entry = audioTurnOutbox.get(turnId);
  if (!entry) return;
  if (entry.ackChannel !== sentChannel) {
    clearAudioTurnAckDeadline(entry);
    entry.ackChannel = sentChannel;
    entry.drainingAt = null;
  }
  clearAudioTurnAckDeadline(entry);
  const timer = setTimeout(() => {
    if (entry.ackTimer !== timer) return;
    entry.ackTimer = null;
    if (
      audioTurnOutbox.get(turnId) !== entry
      || entry.ackChannel !== sentChannel
      || channel !== sentChannel
      || sentChannel.readyState !== "open"
    ) return;
    const draining = audioTurnDrainWaitMs(entry);
    if (draining > 0) {
      armAudioTurnAckDeadline(turnId, sentChannel, draining);
      return;
    }
    telemetry.enqueue({ name: "audio_turn_undelivered", outcome: "timeout" });
    tryAudioTurnAgain(entry);
  }, delay ?? (audioTurnDrainWaitMs(entry)
    || (entry.tries ? AUDIO_TURN_RETRY_MS : AUDIO_TURN_ACK_DEADLINE_MS)));
  entry.ackTimer = timer;
}

// Base64 of the little-endian bytes of a PCM16 window. Built in one pass over a
// bounded (~12 KB) window, so String.fromCharCode's argument limit never bites.
function pcmToBase64(samples) {
  const bytes = new Uint8Array(samples.buffer, samples.byteOffset, samples.byteLength);
  let binary = "";
  for (let i = 0; i < bytes.length; i += 1) binary += String.fromCharCode(bytes[i]);
  return btoa(binary);
}

// A turn id unique enough for a single-user client: the platform uuid when the
// secure context offers it, else time plus randomness. It only has to be
// distinct across this device's turns, which is all the server dedupes by.
function newAudioTurnId() {
  if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
  return `turn-${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

// A newly opened channel carries every turn not yet confirmed, from the start.
// The old queue targeted a channel that is gone; the outbox holds each unacked
// turn whole, so the queue is rebuilt from it — in turn order, each turn once
// and entire — rather than resumed from wherever the dead channel stopped.
function requeueOutboxForNewChannel() {
  retireIneligibleAudioTurns();
  queuedAudioTurns.length = 0;
  for (const entry of audioTurnOutbox.values()) {
    // A channel is exactly what a turn that had given up was missing.
    if (entry.undelivered && !belongsElsewhere(entry)) {
      waitForAudioTurnAgain(entry);
      if (entry.ledger) ensurePendingAudioTurnBubble(entry);
    }
    if (entry.ledger) continue;
    clearAudioTurnTimers(entry);
    entry.ackChannel = null;
    // Whoever had this turn had it over a connection that is gone. The bubble
    // goes back to saying the message is on its way, because it is — a new
    // channel just opened and the turn is being resent over it.
    entry.received = false;
    ensurePendingAudioTurnBubble(entry);
    if (entry.pendingBubble?.isConnected) {
      setVoiceStatus(entry.pendingBubble, "voiceMessageSending");
    }
    armAudioTurnRetry(entry);
    for (const message of entry.messages) queuedAudioTurns.push(message);
  }
}

// audio_turn messages are queued until the channel opens, then drained in
// order — pausing if the reliable channel's buffer backs up, so even a very
// long message cannot overrun it. Also kicked from dataChannel.onopen. Each one
// is tagged with the turn's id and retained in the outbox until the server
// confirms the turn, so a drop before that confirmation resends it, not loses it.
function sendAudioTurn(turn, message) {
  message.turn_id = turn.turnId;
  const entry = audioTurnOutbox.get(turn.turnId);
  if (message.phase === "begin" && entry?.sessionId) {
    message.session_id = entry.sessionId;
  }
  // Behind an older turn whose `end` is not queued: the server keeps one held
  // turn and a `begin` resets it, so nothing of this turn may go before that
  // `end`, not even in the outbox a new channel replays.
  if (turn.heldMessages) {
    turn.heldMessages.push(message);
    return;
  }
  if (entry) entry.messages.push(message);
  queuedAudioTurns.push(message);
  flushQueuedAudioTurns();
}

// The oldest turn whose `end` is not queued yet is free to go on the wire.
function releaseHeldAudioTurns() {
  releaseHeldMessages(
    stoppingTurns.find((record) => record.kind === "turn") ?? currentAudioTurn,
  );
}

function releaseHeldMessages(turn) {
  const held = turn.heldMessages;
  if (!held) return;
  turn.heldMessages = null;
  const entry = audioTurnOutbox.get(turn.turnId);
  for (const message of held) {
    if (entry) entry.messages.push(message);
    queuedAudioTurns.push(message);
  }
  flushQueuedAudioTurns();
}

function reserveLegacyAudioTurn(turnId) {
  const entry = audioTurnOutbox.get(turnId);
  const route = captureRoute();
  return captureRuntime.reserveLegacy({id: turnId,
    owner: entry?.ownershipToken ?? route.owner,
    session: entry?.sessionId ?? route.session});
}

let audioWirePump = null;
function flushQueuedAudioTurns() {
  if (!isActiveChannel()) return;
  retireIneligibleAudioTurns();
  const sendingChannel = channel;
  captureRuntime.pump();
  while (queuedAudioTurns.length) {
    const message = queuedAudioTurns[0];
    if (message.phase === "begin") reserveLegacyAudioTurn(message.turn_id);
    if (!captureRuntime.sendLegacy(message, sendingChannel)) {
      if (audioWirePump === null) {
        audioWirePump = setTimeout(() => {
          audioWirePump = null;
          flushQueuedAudioTurns();
        }, 50);
      }
      return;
    }
    queuedAudioTurns.shift();
    if (message.phase === "end") armAudioTurnAckDeadline(message.turn_id, sendingChannel);
  }
  if (audioWirePump !== null) clearTimeout(audioWirePump);
  audioWirePump = null;
}

function disconnectVoice({ ended = false } = {}) {
  revokeVoiceInput();
  cancelConnectionAttempt();
  captureRuntime?.cutoffParked();
  const peerId = peerConnectionId;
  if (!peerId) {
    disconnectConversation(false, { conversationEnded: true, releaseStandby: true });
    return Promise.resolve();
  }
  if (disconnectAttempt?.peerId === peerId) return disconnectAttempt.promise;
  if (pc) intentionalConnections.add(pc);
  const endedSessionId = openSessionId;
  const attempt = { peerId, promise: null };
  disconnectAttempt = attempt;
  const drainingGraph = freezeCaptureForHangUp();
  // A turn still stopping is a completed message whose `end` is not queued yet:
  // the hang-up waits for it, so it is on the wire and named before the server
  // retires the peer.
  attempt.promise = whenStopsAnswered().then(() => {
    if (drainingGraph && captureGraph === drainingGraph) retireNativeCapture();
    const query = new URLSearchParams({ pc_id: peerId, client_id: offerClientId, ended });
    if (ended && endedSessionId) query.set("session", endedSessionId);
    for (const turnId of unacknowledgedCompletedTurnIds()) {
      query.append("pending_turn", turnId);
    }
    return api(`/api/voice/disconnect?${query}`, {
      method: "POST",
      signal: AbortSignal.timeout(DISCONNECT_POST_TIMEOUT_MS),
    });
  }).finally(async () => {
    // The hang-up can answer before SCTP delivers the released turn.
    // Release the microphone immediately so the track is never left live during the ACK wait.
    if (peerConnectionId === peerId && hiddenPageDisconnect) {
      if (micTrack) micTrack.stop();
      micTrack = null;
      stopMicLevel();
      await hiddenPageDisconnect;
    }
    if (peerConnectionId === peerId) {
      disconnectConversation(false, { conversationEnded: true, releaseStandby: true });
    }
    if (disconnectAttempt === attempt) disconnectAttempt = null;
  });
  return attempt.promise;
}

let hiddenPageDisconnect = null;
// Coming back resumes only a conversation the hide cut off, never one that was
// only being read.
let conversationInterruptedByHide = false;
// An attempt the locked sign-in refused; the unlock resumes it.
let conversationWaitsForUnlock = false;

// Stops the turn being recorded and keeps it as an unsent draft once its
// producer has delivered all it recorded: a lagging worker may still hold it.
function stopAudioTurnAsDraft() {
  stopAudioTurnPartialPersistence();
  const turnId = audioTurnId;
  const record = {
    kind: "draft",
    ...draftSource(turnId, audioTurnOutbox.get(turnId), capturedChunks),
    run: captureRun,
    pressOwned: captureRunPressOwned,
    stopAt: null,
    watchdog: null,
    done: false,
  };
  captureActive = false;
  captureCancelled = false;
  audioTurnHeldMessages = null;
  audioTurnId = null;
  audioTurnSeq = 0;
  capturedChunks = [];
  captureStreamMode = "idle";
  discardAudioTurn(turnId);
  if (!captureGraph) {
    keepAudioTurnDraft(record);
    return;
  }
  stoppingTurns.push(record);
  stopCaptureProducer(record);
}

// The hang-up names what is complete when it posts, so nothing may complete
// while it waits. A turn still recording is kept as an unsent draft, as the
// conversation's end would keep it, and one admitted but not yet recording never
// starts. Turns already stopping still complete, are named, and go first.
function freezeCaptureForHangUp() {
  captureRequested = false;
  if (ledgerCapture(captureGraph)) {
    if (!hasNativeReleasedTurn()) {
      retireNativeCapture();
      return null;
    }
    // Finish the already released cut on its original clone. Input and RTP
    // stop now, and the clone closes as soon as the worker answers the stop.
    captureGraph.ledger.freezeInput(captureClockUs());
    const held = nativeRows.get(nativeGesture);
    if (held) {
      held.ended = true;
      captureRuntime.disarm(nativeGesture);
    }
    nativeGesture = null;
    externalNativeId = null;
    releaseTurnHold();
    applyMicMode();
    void reconcileMicInputPolicy();
    return captureGraph;
  }
  if (captureActive) stopAudioTurnAsDraft();
  if (bufferedTurnMode === null && !heldTurnActive) return;
  micInputPolicyLease += 1; // a start still settling for this gesture gives up
  bufferedTurnMode = null;
  heldTurnActive = false;
  audioTurnAdmissionReserved = false;
  applyMicMode();
  Turn.reset();
}

// A message's end rides the data channel and a hang-up rides HTTP, so either can
// reach the server first: every hang-up names what is still unconfirmed.
function unacknowledgedCompletedTurnIds(sendingChannel = channel) {
  return [...new Set([
    ...[...audioTurnOutbox.values()]
      .filter(entry => !entry.ledger && entry.ackChannel === sendingChannel && entry.messages.at(-1)?.phase === "end")
      .map(entry => entry.turnId),
    ...captureRuntime.pendingEndIds(sendingChannel),
  ])];
}

// One owner-left post per peer, no matter which lifecycle event triggers first.
// Android HOME backgrounding delivers `pagehide` before (often instead of) a
// `visibilitychange`/`hidden` on this emulator, so the prompt signal must be
// fireable from BOTH entrypoints; belting the peer id keeps a peer from being
// announced twice when both fire.
function notifyOwnerLeftServer(ownerPeer, pendingTurnIds = [], sequence = connectionAttemptSequence) {
  // No dedup: on Android/emulator the page fires pagehide/hidden during setup
  // navigations BEFORE any conversation exists, and a boolean would be latched
  // there, suppressing the real background hide later (measured, run11 — the
  // owner-left POST reached the server as `explicit_signal_no_peer` during setup
  // only). Sending on every hide is cheap (server no-ops with no live pipeline,
  // and a repeat for the same live pipeline pushes nothing new).
  // Prompt, explicit owner-left signal, independent of peer-close. The server
  // must know the owner stopped listening RIGHT NOW — mobile/emulator peer-close
  // detection is far too slow to drive a timely push. `keepalive: true` is the
  // load-bearing part: this fires from the pagehide handler, and the page is
  // tearing down behind us. A plain `fetch` there is cancelled by the browser
  // (measured: `api()`'s fetch never reached the server on Android HOME), while
  // `navigator.sendBeacon` — which should survive teardown — ALSO did not flush
  // on this emulator (measured, run7/run8: neither its server signal nor its
  // probe arrived even though the probe-keepalive-fetch at the same hide DID).
  // `fetch(..., {keepalive:true})` is the exact mechanism the already-working
  // telemetry probe uses, so it is the one channel we have measured to deliver
  // at hide. A throw is swallowed — the local peer close below is the backstop.
  // The page, and how far its attempts had got when it left: the server ends this
  // page's conversations and no other device's (C2 §5.1-5.2).
  const query = new URLSearchParams({
    owner_left: "true",
    client_id: offerClientId,
    seq: String(sequence),
  });
  if (ownerPeer) query.set("pc_id", ownerPeer);
  for (const turnId of pendingTurnIds) query.append("pending_turn", turnId);
  void fetch(`/api/voice/disconnect?${query}`, {
    method: "POST",
    keepalive: true,
  }).catch(() => {});
}

function disconnectConversationForHiddenPage(event) {
  stopHiddenReplyRead();
  pendingSpokenReplies.clear();
  captureRuntime?.stopPosting();
  if (peerConnectionId || connectionAttempt || Reconnect.recovering) conversationInterruptedByHide = true;
  if (hiddenPageDisconnect) return hiddenPageDisconnect;
  cancelVoiceMicrophoneRequest();
  const hide = event ? {timeStamp: event.timeStamp, observedAt: performance.now()} : undefined;
  // First, for `visibilitychange` and for a `pagehide` that comes alone: the gesture still held
  // ends before the release below resets capture (R46 10).
  if (!ledgerCapture(captureGraph)) window.VoiceDock?.endGestureForLifecycle();
  const sendingChannel = channel;
  const ownerPeer = peerConnectionId;
  const ownerSequence = connectionAttemptSequence;
  const deadline = performance.now() + AUDIO_TURN_ACK_DEADLINE_MS;
  const waitingForNativeCut = hasNativeReleasedTurn();
  // The synchronous release puts every already-delivered chunk and the closing
  // frame on the still-open channel before anything can close it. Keep only the
  // transport alive for one bounded ACK wait; if no terminal ACK arrives, the
  // outbox entry remains and the final disconnect persists that fallback.
  // A hide may drain a released turn's reads; `pagehide` and `freeze` cut that drain off.
  releaseVoiceCaptureForEndedConversation({
    persist: false,
    releaseStandby: true,
    drain: true,
    hide,
  });
  hiddenPageDisconnect = (async () => {
    if (waitingForNativeCut) {
      let timer;
      await Promise.race([whenStopsAnswered(), new Promise(resolve => {
        timer = setTimeout(resolve, Math.max(deadline - performance.now(), 0));
      })]);
      clearTimeout(timer);
    }
    if (channel === sendingChannel) flushQueuedAudioTurns();
    const completedTurnIds = unacknowledgedCompletedTurnIds(sendingChannel);
    notifyOwnerLeftServer(ownerPeer, completedTurnIds, ownerSequence);
    const remaining = Math.max(deadline - performance.now(), 0);
    await Promise.all(completedTurnIds.map(turnId => waitForAudioTurnAcknowledgement(turnId, sendingChannel, remaining)));
    if (channel === sendingChannel && peerConnectionId === ownerPeer && connectionAttemptSequence === ownerSequence) {
      disconnectConversation(false, {
        conversationEnded: true,
        releaseStandby: true,
        notifyServer: completedTurnIds.length > 0,
        resumeMicrophone: true,
        // This is the hide's own end: its drain still ends on proof or the backstop.
        cutParked: false,
      });
    }
    void telemetry.flush();
  })();
  const pendingDisconnect = hiddenPageDisconnect;
  void pendingDisconnect.then(() => {
    if (hiddenPageDisconnect === pendingDisconnect) hiddenPageDisconnect = null;
  });
  return hiddenPageDisconnect;
}

window.addEventListener("pagehide", event => {
  // Start fallback writes while the pagehide handler is still on the stack.
  // The ACK wait's finalizer may never run once the page is frozen or killed.
  void disconnectConversationForHiddenPage(event);
  cancelConnectionAttempt();
  captureRuntime?.cutoff({pagehide: true});
  for (const entry of audioTurnOutbox.values()) {
    if (entry.messages.at(-1)?.phase === "end") persistAudioTurn(entry.turnId);
  }
  void telemetry.flush();
});

document.addEventListener("freeze", event => { void disconnectConversationForHiddenPage(event); cancelConnectionAttempt(); captureRuntime?.cutoff(); void telemetry.flush(); });

function requireCurrentConnectionAttempt(attempt) {
  if (connectionAttempt !== attempt || attempt.controller.signal.aborted) {
    throw new DOMException("Connection attempt superseded", "AbortError");
  }
}

function cleanupConnectionAttempt(connection, dataChannel, answeredPeerId) {
  const ownsChannel = channel === dataChannel;
  const ownsConnection = pc === connection;
  const ownsPeerId = Boolean(
    answeredPeerId
    && peerConnectionId === answeredPeerId
    && disconnectAttempt?.peerId !== answeredPeerId
    && hiddenPageDisconnect === null
  );
  if (ownsChannel) {
    activeChannel = null;
    channel = null;
    turnHoldActive = false;
  }
  if (ownsConnection) {
    pc = null;
    micSender = null;
    micSenderRoute = null;
    applyMicMode();
  }
  if (ownsPeerId) {
    setPeerConnection(null);
    const query = new URLSearchParams({ pc_id: answeredPeerId, client_id: offerClientId, ended: false });
    void fetch(`/api/voice/disconnect?${query}`, {
      method: "POST",
    }).catch(() => {});
  }
  if (connection) stopStatsSampling(connection, false);
  stopCandidatePosts(connection);
  try { dataChannel?.close(); } catch { /* already closed */ }
  try { connection?.close(); } catch { /* already closed */ }
  if (ownsConnection) {
    botAudio.srcObject = null;
    stopListeningForBotAudio();
  }
}

function hasRelayCandidate(connection) {
  // Under trickle the posted SDP no longer carries the candidates — they arrive
  // afterwards on the wire — so the relay's presence is tracked on the peer the
  // moment it is gathered, as well as still being readable from the SDP for a
  // non-trickle peer. Either path proving a relay exists ends the wait.
  if (connection.__relayGathered) return true;
  return (connection.localDescription?.sdp || "").includes("typ relay");
}

function hasWorkingPath(connection) {
  // ICE's entire job is to decide which candidate actually delivers packets, and
  // by the time this is asked it has already run: the offer is posted, the answer
  // applied and the candidates flushed. So when it reports a connected transport,
  // the question this module exists to ask — is the peer reachable — is answered,
  // and answered by the component that measured it rather than inferred from the
  // KIND of candidate that happened to be gathered.
  //
  // `completed` is included because it is what a peer that has finished checking
  // settles into; treating it as anything other than success would fail the
  // healthiest state ICE has.
  return (
    connection.iceConnectionState === "connected" ||
    connection.iceConnectionState === "completed"
  );
}

function noRelayError(connection) {
  // Whichever way it ended — gathering finished, or the budget did — the fact is
  // the same: no relay, so no reachable offer. Report it and fail the attempt.
  const complete = connection.iceGatheringState === "complete";
  telemetry.enqueue({ name: "signaling_state", outcome: complete ? "error" : "timeout" });
  // The relay is the only path this deployment has, so this error ends the
  // attempt — and on its own it names the symptom and stops there. The browser
  // is the one party that knows WHY a turn: url yielded nothing, and it says so
  // on `icecandidateerror`; carry that here, so a refused allocation or an
  // unreachable relay reads as one line instead of a packet capture. Empty when
  // the browser reported nothing, which is itself worth being able to see.
  const reported = connection.__candidateErrors || [];
  const because = reported.length ? ` (${reported.join("; ")})` : "";
  return new Error(
    (complete
      ? "ICE gathering finished with no relay candidate"
      : "ICE relay candidate did not arrive in time") + because,
  );
}

function waitForIceGathering(connection, signal) {
  // For the client this was written for — a phone, off this network — the
  // server offers only a host candidate it cannot route to, and the TURN relay
  // is the only way in. This wait makes that failure visible early instead of
  // as a silent dead peer: it ends on the relay arriving, or on ICE reporting a
  // path, or on ICE itself reporting `failed`. An off-network phone that can
  // neither allocate a relay nor reach a host path therefore fails no faster
  // than the budget — ICE only reaches `failed` after all pairs exhaust their
  // connectivity checks, often longer than OFFER_BUDGET_MS — but it DOES fail,
  // and it never hangs. The trade is deliberate: a fast-local client (the e2e
  // lane's browser, on the Docker host) reaches the host candidate directly and
  // would otherwise be torn down mid-connect by a premature `gathering complete`
  // reject before its direct pair finished checking.
  //
  // That premise holds for the PHONE, but it does not hold everywhere. A client
  // on the same network as the server reaches the host candidate directly and
  // needs no relay at all. So the wait ends on reachability, of which a relay
  // candidate is one proof and a connected peer is a better one.
  //
  // It used to wait for completion, on the reasoning that posting early omits
  // later transports and the end marker. Measured, that reasoning cost ten
  // seconds on every connect and bought nothing: the relay arrives at ~180ms,
  // and the TURN-over-TCP allocation behind it neither completes nor errors, so
  // gathering never reaches "complete" at all and the full budget is spent
  // waiting for a marker that is never coming. Any client reaching the relay
  // through a published port pays this, the phone over Tailscale included.
  // The budget remains the path of last resort for deciding there is NO
  // relay. Gathering "complete" alone no longer does: it now only fails when
  // ICE itself has reached "failed" (rare — ICE's own checks usually outrun
  // the budget), because a "complete"-while-"checking" peer is still
  // establishing and must not be torn down here.
  //
  // "No relay" is NOT the same fact as "not reachable", though, and conflating
  // them cost this connect path a working peer on every run where the direct
  // path was quick. Chromium stops gathering the moment ICE has a pair that is
  // writable and receiving (`stop_gather_on_strongly_connected`, on by default),
  // silently errors the ports still mid-allocation and discards whatever they
  // return afterwards. Gathering therefore reaches "complete" with no relay
  // candidate precisely BECAUSE the connection succeeded — and the faster the
  // network, the more reliably it happens. Failing on that reading tears down a
  // peer ICE had already connected, which is what `hasWorkingPath` is here to
  // stop. The failing case the veto exists for is unchanged and still fails: no
  // relay AND no connection.
  if (hasRelayCandidate(connection) || hasWorkingPath(connection)) {
    return Promise.resolve();
  }
  // Reached after gathering already finished: a relay or a connected path would
  // have resolved above, so decide — but only fail if ICE itself has failed. A
  // `complete`-while-`checking` peer is still establishing and must not be torn
  // down here (covered by `onFailed`/budget in the async path).
  if (connection.iceGatheringState === "complete" && connection.iceConnectionState === "failed") {
    return Promise.reject(noRelayError(connection));
  }
  if (signal.aborted) {
    return Promise.reject(
      new DOMException("Connection attempt superseded", "AbortError"),
    );
  }
  return new Promise((resolve, reject) => {
    let settled = false;
    const finish = (error = null) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      connection.removeEventListener("icecandidate", onCandidate);
      connection.removeEventListener("iceconnectionstatechange", onConnected);
      connection.removeEventListener("iceconnectionstatechange", onFailed);
      connection.removeEventListener("icegatheringstatechange", onGathering);
      signal.removeEventListener("abort", onAbort);
      if (error) reject(error); else resolve();
    };
    // Reachable by either proof: a relay candidate to carry the offer, or ICE
    // reporting it already found a path. Whichever lands first ends the wait.
    const decide = () => (
      hasRelayCandidate(connection) || hasWorkingPath(connection)
        ? null
        : noRelayError(connection)
    );
    const onCandidate = () => {
      // The offer is reachable the moment a relay exists; later candidates
      // refine the route, and none of them is worth the wait they cost.
      if (hasRelayCandidate(connection)) finish(null);
    };
    const onConnected = () => {
      // The other proof, and the one that arrives when gathering was cut short:
      // ICE says the peer is connected, so there is nothing left to wait for.
      if (hasWorkingPath(connection)) finish(null);
    };
    const onFailed = () => {
      // ICE itself has ruled the attempt unreachable — nothing will connect, so
      // reject now rather than let the budget run out first.
      if (connection.iceConnectionState === "failed") finish(decide());
    };
    const onGathering = () => {
      // `gathering complete` is NOT a verdict on reachability. On a fast local
      // network Chromium finishes gathering while ICE's connectivity checks
      // over the host / peer-reflexive pair are still `checking` (the TURN
      // allocation may not have returned a relay candidate yet either), so a
      // reject here tears down a peer that is about to connect on the direct
      // path. Only a relay arriving (`onCandidate`) or ICE reporting a path
      // (`onConnected`) ends the wait early; a genuine failure is caught by
      // `onFailed`, and the budget is the backstop. Reject here ONLY if ICE has
      // already failed — otherwise decide nothing and let the real signals land.
      if (connection.iceGatheringState !== "complete") return;
      if (connection.iceConnectionState === "failed") finish(decide());
    };
    const onAbort = () => finish(
      new DOMException("Connection attempt superseded", "AbortError"),
    );
    const timer = setTimeout(() => finish(decide()), OFFER_BUDGET_MS);
    connection.addEventListener("icecandidate", onCandidate);
    connection.addEventListener("iceconnectionstatechange", onConnected);
    connection.addEventListener("iceconnectionstatechange", onFailed);
    connection.addEventListener("icegatheringstatechange", onGathering);
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

// The offer POST used to be the one unbounded wait in the client, and it sits
// on the path to starting a conversation. Its abort signal fires on
// supersession, never on elapsed time, so a server that accepted and went quiet
// was left to the browser's own default — minutes, with nothing moving on
// screen. Saying so while the wait runs is the transport's job; ending it is
// this one's.
const OFFER_BUDGET_MS = 10000;
// The server answers an offer or refuses it within ten seconds (`_ANSWER_WITHIN_S`);
// the rest is for its word to arrive, so an answer given late is not thrown away.
const OFFER_ANSWER_BUDGET_MS = 12000;
const CANDIDATE_POST_CONCURRENCY = 2;
const CANDIDATE_POST_QUEUE_LIMIT = 32;
const CANDIDATE_POST_TIMEOUT_MS = 5000;
// The server answers a hang-up at once and retires the peer behind it
// (`wait_for_departure=False`), so it is bounded like a candidate post: a server
// that never answers cannot keep the conversation from ending.
const DISCONNECT_POST_TIMEOUT_MS = CANDIDATE_POST_TIMEOUT_MS;

// How long a peer that has gone quiet is left alone before it is replaced.
// Long enough for the things that heal by themselves — a Wi-Fi roam, an ICE
// consent refresh — and short enough that a real drop is repaired within seconds.
const QUIET_PEER_GRACE_MS = 3000;

// How long a data channel may stay closed on a peer that has connected before
// that peer is the dead shape of 2026-07-24, one that connected and never
// carried, and a waiting message starts a recovery. A live channel opens tens
// of milliseconds after its peer (about 50 ms on the production host, 2026-11-24), so this is
// far past progress.
const CHANNEL_OPEN_GRACE_MS = 3000;
const peerConnectedAt = new WeakMap();

// Ask for a connection for a message its channel cannot carry. A channel on a
// peer still connecting, or inside its grace, is left to open: a new attempt now
// would tear down the peer about to carry, and for a conversation nothing has
// named yet it would open a second one.
// An open channel carries nothing while a released turn waits for the `session` frame that
// names its conversation; one whose frame never comes is the dead shape too.
function channelAwaitsItsName(candidate) {
  return candidate?.readyState === "open" && openSessionId === null && hasNativeReleasedTurn();
}

function connectUnlessChannelIsOpening() {
  const opening = channel;
  if (opening?.readyState === "connecting" || channelAwaitsItsName(opening)) {
    const state = pc?.connectionState;
    if (state === "new" || state === "connecting") return;
    if (state === "connected") {
      const left = CHANNEL_OPEN_GRACE_MS - (Date.now() - peerConnectedAt.get(pc));
      if (left > 0) setTimeout(() => recoverUnopenedChannel(opening), left);
      else recoverUnopenedChannel(opening);
      return;
    }
  }
  void startConversation().catch(observeConnectionRejection);
}

// The grace ran out on a channel still closed. Replacing its peer is a recovery
// like any other. One already running owns that.
function recoverUnopenedChannel(opening) {
  if (channel !== opening || (opening.readyState !== "connecting" && !channelAwaitsItsName(opening))) return;
  // The owner is leaving this conversation and its hang-up is on its way.
  if (intentionalConnections.has(pc)) return;
  // The page is hidden and disconnects once its released turn is cut.
  if (hiddenPageDisconnect) return;
  if (Reconnect.recovering) return;
  if (connectionAttempt) {
    // A live attempt owns the wire; look again once it has settled.
    void connectionAttempt.promise
      .catch(() => {})
      .then(() => recoverUnopenedChannel(opening));
    return;
  }
  Reconnect.schedule(() => {
    if (connectionAttempt) {
      console.info("[recovery] skipped unopened-channel retry: an attempt is in flight");
      return;
    }
    // Replaced or carrying by now; one that closed meanwhile still needs this.
    if (channel !== opening || (opening.readyState === "open" && !channelAwaitsItsName(opening))) return;
    void startConversation().catch(observeConnectionRejection);
  });
}

// Post one trickled ICE candidate to the server's candidate endpoint. Failures
// are logged and swallowed: the relay path already exists by the time the
// answer arrives, so a dropped refinement candidate cannot break the
// connection, and inventing new telemetry for it would widen the
// schema/metrics allow-lists the server already counts every candidate through.
async function postTrickledCandidate(pcId, candidate, parentSignal) {
  const json = candidate.toJSON();
  const controller = new AbortController();
  const abort = () => controller.abort();
  parentSignal.addEventListener("abort", abort, { once: true });
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    abort();
  }, CANDIDATE_POST_TIMEOUT_MS);
  try {
    const response = await fetch(
      `/api/voice/candidate?pc_id=${encodeURIComponent(pcId)}`,
      {
        method: "POST",
        priority: "low",
        signal: controller.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          candidate: json.candidate,
          sdpMid: json.sdpMid ?? null,
          sdpMLineIndex: json.sdpMLineIndex ?? null,
        }),
      },
    );
    if (!response.ok) {
      console.warn("[voice] trickled candidate rejected", response.status);
    }
  } catch (error) {
    if (timedOut) console.warn("[voice] trickled candidate post timed out");
    else if (!parentSignal.aborted) {
      console.warn("[voice] trickled candidate post failed", error);
    }
  } finally {
    clearTimeout(timer);
    parentSignal.removeEventListener("abort", abort);
  }
}

function isRelayCandidate(candidate) {
  return candidate.candidate?.includes(" typ relay") === true;
}

function createCandidateDispatcher(connection, pcId) {
  const queue = [];
  const controller = new AbortController();
  let active = 0;

  const pump = () => {
    while (
      !controller.signal.aborted
      && active < CANDIDATE_POST_CONCURRENCY
      && queue.length
    ) {
      const candidate = queue.shift();
      active += 1;
      void postTrickledCandidate(pcId, candidate, controller.signal).finally(() => {
        active -= 1;
        pump();
      });
    }
  };
  const dispatcher = {
    enqueue(candidate) {
      if (controller.signal.aborted) return;
      const relay = isRelayCandidate(candidate);
      if (queue.length >= CANDIDATE_POST_QUEUE_LIMIT) {
        if (!relay) return;
        const replaceIndex = queue.findIndex((queued) => !isRelayCandidate(queued));
        if (replaceIndex < 0) return;
        queue.splice(replaceIndex, 1);
      }
      if (relay) {
        const firstNonRelay = queue.findIndex((queued) => !isRelayCandidate(queued));
        if (firstNonRelay < 0) queue.push(candidate);
        else queue.splice(firstNonRelay, 0, candidate);
      } else {
        queue.push(candidate);
      }
      pump();
    },
    stop() {
      queue.length = 0;
      controller.abort();
    },
  };
  candidateDispatchers.set(connection, dispatcher);
  return dispatcher;
}

function stopCandidatePosts(connection) {
  const dispatcher = candidateDispatchers.get(connection);
  if (!dispatcher) return;
  candidateDispatchers.delete(connection);
  dispatcher.stop();
}

// C2 §7 items 3-4: main tells this page an answer landed and asks it to show it. The
// page says so (`answer_shown`) only once it has proved the answer is on its screen:
// the landing's stored reply drawn in the conversation it shows, the page and that
// transcript in view, on the channel the ask came on (R30 H). Anything short of that says nothing, and
// main pushes the answer after its show deadline: noise at worst, never a lost one.
const LANDING_ID_MAX_CHARS = 256;
// As the control protocol bounds the lists it carries (`_MAX_LISTED_IDS`).
const LANDING_TURNS_MAX = 256;
// Landings rendered while the page or its transcript was out of view, acknowledged
// when both are back.
const landingsAwaitingView = new Map();
const LANDINGS_AWAITING_VIEW_MAX = 32;
// The root's mark of each surface that, while open, covers the transcript: the
// Sessions slide-over (a docked rail sits beside it and marks nothing) and a sheet.
// Memory hides the transcript itself, and a modal dialog covers it however it opened
// (R32). Focus mode is no cover: it is the live conversation's voice-first view,
// where the answer is heard.
const TRANSCRIPT_COVERS = Object.freeze(["sessions-open", "sheet-open"]);
// Landings another conversation of the session made (`cross_slot`) whose playback
// this page already asked for in focus mode, so it is asked for once (R34 c).
const landingsPlayed = new Set();

// Focus mode covers the transcript with the voice-first view: there, a landing this
// page never streamed is perceivable only once heard (R34 c).
function focusModeOpen() {
  return document.documentElement.classList.contains("focus-active");
}

function isHardLocked() {
  const classes = document.documentElement.classList;
  return classes.contains("therapy-covered") && !classes.contains("therapy-visual-only");
}

// In view: the page is visible, and so is its transcript, with nothing over it.
function transcriptInView() {
  const root = document.documentElement;
  return document.visibilityState === "visible"
    && !root.classList.contains("therapy-covered")
    && !chat.hidden
    && !TRANSCRIPT_COVERS.some((cover) => root.classList.contains(cover))
    && !document.querySelector("dialog:modal");
}

// One line per landing, saying what this page made of it: whatever the outcome, an
// owner's "I saw it and was still pushed" has its answer in the console.
function noteLanding(landing, outcome) {
  console.info(`[landing] ${landing.landingId} ${outcome}`);
}

function landingFromMessage(msg) {
  const landingId = msg?.landing_id;
  const sessionId = msg?.session_id;
  const assistantTurnIds = msg?.assistant_turn_ids;
  const clientTurnIds = msg?.client_turn_ids;
  if (
    typeof landingId !== "string" || !landingId || landingId.length > LANDING_ID_MAX_CHARS
    || typeof sessionId !== "string" || !sessionId
    || !Array.isArray(assistantTurnIds) || assistantTurnIds.length > LANDING_TURNS_MAX
    || !assistantTurnIds.every((id) => Number.isSafeInteger(id))
    || !Array.isArray(clientTurnIds) || clientTurnIds.length > LANDING_TURNS_MAX
    || !clientTurnIds.every((id) => typeof id === "string")
  ) return null;
  return {
    landingId,
    sessionId,
    assistantTurnIds: assistantTurnIds.map(String),
    clientTurnIds: new Set(clientTurnIds),
    crossSlot: msg?.cross_slot === true,
  };
}

// Drawn: every stored reply the landing wrote, in the conversation the page shows.
// A landing that names no stored reply cannot be proved shown. Drawn is not seen:
// that also takes the transcript in view (`transcriptInView`).
function landingIsDrawn(landing) {
  if (landing.sessionId !== openSessionId || !landing.assistantTurnIds.length) {
    return false;
  }
  const drawn = new Set(
    [...chat.querySelectorAll(".msg.assistant")]
      .filter((message) => message.dataset.sessionId === landing.sessionId)
      .map((message) => message.dataset.turnId),
  );
  return landing.assistantTurnIds.every((turnId) => drawn.has(turnId));
}

function landingAckSuperseded(landing, askedOn, viewGeneration) {
  if (
    channel === askedOn && askedOn.readyState === "open"
    && conversationViewGeneration === viewGeneration
  ) return false;
  noteLanding(landing, "superseded");
  return true;
}

function awaitLandingView(landing, askedOn, viewGeneration) {
  landingsAwaitingView.set(landing.landingId, { landing, askedOn, viewGeneration });
  if (landingsAwaitingView.size > LANDINGS_AWAITING_VIEW_MAX) {
    landingsAwaitingView.delete(landingsAwaitingView.keys().next().value);
  }
}

function landingReply(landing) {
  return [...chat.querySelectorAll(".msg.assistant")].find(
    (message) => message.dataset.sessionId === landing.sessionId
      && message.dataset.turnId === landing.assistantTurnIds[0],
  );
}

function acknowledgeLandingsAwaitingView() {
  if (!landingsAwaitingView.size || !transcriptInView()) return;
  for (const { landing, askedOn, viewGeneration } of [...landingsAwaitingView.values()]) {
    acknowledgeLandingInView(landing, askedOn, viewGeneration);
  }
}

// Back in view: the page shown again, or the transcript uncovered or unhidden. A
// dialog's `close` does not bubble, so it is heard on its way down.
document.addEventListener("visibilitychange", acknowledgeLandingsAwaitingView);
document.addEventListener("close", acknowledgeLandingsAwaitingView, { capture: true });
const transcriptUncovered = new MutationObserver(acknowledgeLandingsAwaitingView);
transcriptUncovered.observe(document.documentElement, {
  attributes: true,
  attributeFilter: ["class"],
});
transcriptUncovered.observe(chat, { attributes: true, attributeFilter: ["hidden"] });

function fetchWithCrisisCountry(path, options = {}) {
  const send = window.CrisisResources?.fetchWithConfirmedCountry;
  if (send) return send(path, options);
  const headers = new Headers(options.headers);
  headers.set("X-Therapy-Confirmed-Crisis-Country", "unknown");
  return fetch(path, { ...options, headers });
}

async function postOffer(url, description, attempt, deadline) {
  // Same relative form as before: callers and observers read the path. The page
  // acks each answer it proves it showed, so main shows it one (C2 §7 item 3).
  const order = new URLSearchParams({
    client_id: offerClientId,
    seq: String(attempt.id),
    answer_shown: "1",
  });
  const orderedUrl = `${url}${url.includes("?") ? "&" : "?"}${order}`;
  requireCurrentConnectionAttempt(attempt);
  const started = performance.now();
  const requestDeadline = Math.min(deadline, started + OFFER_ANSWER_BUDGET_MS);
  if (started >= requestDeadline) throw new Error("Offer timed out");

  const signal = attempt.controller.signal;
  const controller = new AbortController();
  let rejectAbort;
  const aborted = new Promise((_, reject) => { rejectAbort = reject; });
  const stop = (error) => {
    rejectAbort(error);
    controller.abort(error);
  };
  const cancel = () => stop(signal.reason);
  signal.addEventListener("abort", cancel, { once: true });
  const timer = setTimeout(
    () => stop(new Error("Offer timed out")), requestDeadline - started,
  );
  try {
    const exchange = fetchWithCrisisCountry(orderedUrl, {
      method: "POST",
      priority: "high",
      headers: { "Content-Type": "application/json", traceparent: telemetry.traceparent },
      body: JSON.stringify({ sdp: description.sdp, type: description.type }),
      signal: controller.signal,
    }).then(async (response) => {
      const answer = response.ok ? await response.json() : null;
      const reason = await offerRetryReason(response);
      return { response, answer, reason };
    });
    const result = await Promise.race([exchange, aborted]);
    requireCurrentConnectionAttempt(attempt);
    if (performance.now() >= requestDeadline) {
      const error = new Error("Offer timed out");
      controller.abort(error);
      throw error;
    }
    return result;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", cancel);
  }
}

const OFFER_RETRY_PATIENCE_MS = 90000;
const WARMING_RETRY_MS = 3000;
const OFFER_RETRY_FALLBACK_MS = 500;
const OFFER_RETRY_JITTER_MS = 250;

function offerRetryDelay(response, reason) {
  const retryAfter = response.headers.get("Retry-After");
  const seconds = Number(retryAfter);
  const asked = Number.isFinite(seconds)
    ? seconds * 1000
    : Date.parse(retryAfter) - Date.now();
  const minimum = ["warming", "full"].includes(reason) ? WARMING_RETRY_MS : OFFER_RETRY_FALLBACK_MS;
  return Math.max(minimum, asked || 0) + Math.random() * OFFER_RETRY_JITTER_MS;
}

async function offerRetryReason(response) {
  if (response.status === 429) return "rate_limited";
  if (response.status !== 503) return null;
  try {
    const { reason, full } = (await response.json())?.detail ?? {};
    if (full === true) return "full";
    return reason === "warming" || reason === "busy" ? reason : null;
  } catch {
    return null;
  }
}

function waitForOfferRetry(delay, signal) {
  if (signal.aborted) return Promise.reject(signal.reason);
  return new Promise((resolve, reject) => {
    const abort = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", abort);
      resolve();
    }, delay);
    signal.addEventListener("abort", abort, { once: true });
  });
}

async function postOfferUntilTheServerIsUp(url, description, attempt, onAttempt) {
  let deadline = performance.now() + OFFER_RETRY_PATIENCE_MS;
  let announced = false;
  const opened = openSessionId;
  for (;;) {
    onAttempt();
    const { response, answer, reason } = await postOffer(url, description, attempt, deadline);
    if (response.ok) return answer;
    if (reason === null) {
      const error = new Error(`Offer failed (${response.status})`);
      error.status = response.status;
      throw error;
    }
    // The server is there. Starting or busy, it may still take this offer; with every place
    // taken it answers what is posted to it, and the wait for a place has no end.
    if (reason === "full") deadline = performance.now() + OFFER_RETRY_PATIENCE_MS;
    Reconnect.progress();
    const delay = offerRetryDelay(response, reason);
    const failure = reason === "warming"
      ? "Offer failed (the server is still starting)"
      : `Offer failed (${response.status})`;
    if (performance.now() + delay >= deadline) throw new Error(failure);
    requireCurrentConnectionAttempt(attempt);
    if (reason === "warming" && !announced) {
      // Announce once so the status live region stays quiet between retries.
      setStatus(I18n.t("serverStarting"), "connecting");
      announced = true;
    }
    await waitForOfferRetry(delay, attempt.controller.signal);
    requireCurrentConnectionAttempt(attempt);
    if (performance.now() >= deadline) throw new Error(failure);
    // A message posted while this waited may have opened a conversation: the next one belongs in it.
    if (openSessionId && openSessionId !== opened) url = `/api/offer?session=${encodeURIComponent(openSessionId)}`;
  }
}

async function connect(
  opts,
  attempt,
  conversationIntent = conversationIntentFor(opts),
) {
  setStatus("connecting…", "connecting");
  Transport.observe({ peer: "new", channel: null });
  historyLoaded = false;
  // This connection owns the transcript from here, so any read still in flight
  // is about a conversation that is no longer the one on screen. Reading was
  // already meant to yield to a connection, but only to an established one —
  // and there is no peer to yield to for the whole of connecting, which is the
  // window a read gets abandoned in, because giving up on one conversation and
  // asking for another is a single tap.
  conversationReadSequence += 1;
  // Activating the conversation being read keeps it on screen: it is already
  // the transcript this connection is about, and clearing it would blank what
  // the owner was reading for as long as connecting takes.
  const resuming = opts.newSession ? null : opts.sessionId || resumableSessionId;
  if (!resuming || resuming !== openSessionId) {
    setConversationOwnershipToken(conversationIntent.ownershipToken);
    resetTranscript(true);
    // Only a resume has a transcript coming; a fresh conversation would be
    // promising content that will never arrive.
    if (resuming) showTranscriptSkeleton();
  }
  // Per connection, because the grace belongs to the peer that went quiet: a
  // replacement must never be held up by the silence of the one it replaced.
  let quietPeerGrace = null;
  let quietSince = 0; // when it went quiet; 0 whenever it is carrying
  let connection = null;
  let dataChannel = null;
  let channelOpened = false;
  let serverControlReady = false;
  let controlReadyAdvertised = false;
  let answeredPeerId = null;
  let connected = false;
  // Trickled candidates gathered before the answer arrives. The offer now posts
  // immediately, so candidates can land before the server has a remote
  // description to attach them to; they are buffered and flushed once the
  // answer proves the offer was received, then each later candidate is posted
  // live. A peer whose offer was superseded must not keep posting into the
  // conversation that replaced it.
  let pendingIceCandidates = [];
  let trickleFlushed = false;
  let tricklePcId = null;
  let candidateDispatcher = null;
  try {
    // A locked sign-in refuses every request with 423; wait for the unlock.
    if (isHardLocked()) {
      await waitForPageUncovered(attempt.controller.signal);
    }
    enterStage(attempt, "peer_setup");
    const servers = await iceServers(attempt.controller.signal);
    // Give an already-resolved voice request a turn before synchronous peer setup.
    if (voiceMicrophoneRequest && !micTrack) await Promise.resolve();
    requireCurrentConnectionAttempt(attempt);
    // `max-bundle`: a single DTLS transport carries every m-line, so the SCTP
    // (data-channel) transport is never created standalone and then discarded
    // during BUNDLE consolidation — which would emit a `dtls closed` on the
    // discarded object mid-connect (AC-17).
    connection = new RTCPeerConnection({ iceServers: servers, bundlePolicy: "max-bundle" });
    pc = connection;
    // Buffer every candidate the moment the peer exists, so none that arrives
    // before the answer is lost. The listener stays attached for the whole
    // attempt; after the answer flushes the buffer it keeps posting live.
    connection.addEventListener("icecandidate", (event) => {
      if (pc !== connection) return;
      if (!event.candidate) return; // end-of-candidates; the server needs none
      // A relay candidate proves the network has a path, and the no-relay
      // decision below can no longer read it from the posted SDP under trickle —
      // it now arrives on the wire here. Record it directly on the peer.
      if (event.candidate.candidate?.includes("typ relay")) {
        connection.__relayGathered = true;
      }
      if (!trickleFlushed) {
        pendingIceCandidates.push(event.candidate);
        return;
      }
      candidateDispatcher?.enqueue(event.candidate);
    });
    // Every reason a candidate failed to materialise, kept for the no-relay
    // error above to explain itself with. Deduplicated because the same relay
    // failing on both transports and every network interface says the same
    // thing several times over, and capped because a network that refuses
    // everything must not grow this for the length of the attempt.
    connection.addEventListener("icecandidateerror", (event) => {
      if (pc !== connection) return;
      const errors = connection.__candidateErrors || (connection.__candidateErrors = []);
      const reported =
        `${event.url || "?"} from ${event.address || "?"}:${event.port ?? "?"}`
        + ` -> ${event.errorCode} ${event.errorText || ""}`;
      if (errors.includes(reported) || errors.length >= 8) return;
      errors.push(reported);
    });
    // SCTP first makes the data-channel m-line the BUNDLE primary (mid 0). The
    // browser/aiortc then discard the *audio* transport's standalone DTLS object
    // during BUNDLE consolidation rather than `pc.sctp.transport` — which would
    // otherwise emit an in-window `dtls closed` on the discarded object (AC-17).
    dataChannel = connection.createDataChannel("chat", { ordered: true });
    // Exactly one media transceiver. Pipecat assigns media by creation index
    // (audio=0, video=1); the former addTrack + recvonly pair made a second
    // audio m-line look like video. `sendrecv` carries the bot now and reserves
    // the microphone sender that receives the late OS track without another
    // offer. Keep it after SCTP: data-channel-first is AC-17's BUNDLE contract.
    const audioTransceiver = connection.addTransceiver("audio", {
      direction: "sendrecv",
    });
    micSender = audioTransceiver.sender;
    micSenderRoute = {
      sender: micSender,
      revision: 0,
      appliedRevision: 0,
      tail: Promise.resolve(),
      desiredTrack: null,
    };
    if (channel && channel !== dataChannel) {
      clearAudioTurnAckDeadlinesForChannel(channel);
    }
    activeChannel = null;
    channel = dataChannel;
    let offerPostedAt = null;

    const advertiseControlReady = () => {
      if (controlReadyAdvertised || !channelOpened || !serverControlReady) return;
      if (pc !== connection || channel !== dataChannel) return;
      controlReadyAdvertised = true;
      if (!channelAwaitsItsName(dataChannel)) Reconnect.stop();
      voiceOutbox?.retryNow();
      setStatus("listening", "listening");
    };

    const activateOpenChannel = () => {
      if (channelOpened) return;
      if (pc !== connection || channel !== dataChannel) return;
      channelOpened = true;
      Reconnect.progress();
      telemetry.enqueue({
        name: "data_channel_state",
        outcome: "connected",
        duration_ms: offerPostedAt === null
          ? undefined : Math.min(600000, performance.now() - offerPostedAt),
      });
      sampleTransportProbe(connection, dataChannel, "healthy");
      // Nothing is being said on it yet, whatever its sound element reports.
      window.Companion?.setServerPresence?.("listening");
      Transport.observe({ channel: dataChannel.readyState });
      dataChannel.send(JSON.stringify({
        type: "client_ready",
        capabilities: VOICE_CLIENT_CAPABILITIES,
      }));
      activeChannel = dataChannel;
      captureRuntime.setPeer({lease: dataChannel, channel: dataChannel, ...captureRoute()});
      window.CrisisResources?.announce?.(dataChannel);
      sendReplyLanguage();
      if (conversationStylePending === 0) sendConversationStyle();
      sendSpeakerOverride();
      if (turnHoldActive) {
        dataChannel.send(JSON.stringify({ type: "turn_hold", active: true }));
      }
      sendUserSpeaking(true, "heartbeat");
      flushQueuedMessages();
      // A turn buffered before the peer came up, or one sent on a channel that
      // dropped before the server confirmed it: this channel carries it now.
      requeueOutboxForNewChannel();
      flushQueuedAudioTurns();
      advertiseControlReady();
    };
    dataChannel.onopen = activateOpenChannel;
    dataChannel.onmessage = (event) => {
      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch (error) {
        console.error("[invalid data-channel message]", error);
        telemetry.enqueue({ name: "data_channel_state", outcome: "error" });
        return;
      }
      if (captureRuntime.ack(msg, dataChannel)) return;
      if (pc !== connection || channel !== dataChannel) return;
      if (msg.type === "idle_disconnect") {
        backgroundIdleDeparted = true;
        intentionalConnections.add(connection);
        disconnectConversation(false, {
          conversationEnded: true,
          releaseStandby: true,
          resumeMicrophone: true,
        });
        return;
      }
      if (msg.type === "answer_playout") {
        handleLivePlayout(msg, connection, dataChannel);
        return;
      }
      if (msg.type === "reply_speaking") {
        handleReplySpeaking(msg);
        return;
      }
      // A session frame keeps compatibility with servers predating explicit readiness.
      if (msg.type === "control_ready" || msg.type === "session") {
        serverControlReady = true;
        advertiseControlReady();
      }
      if (msg.type === "session" && msg.capabilities?.includes?.("voice_turn_upload_v1")) {
        captureRuntime.allowPosts(dataChannel);
      }
      if (msg.type === "session") {
        captureRuntime.setSegmentUploadEnabled(
          Boolean(msg.capabilities?.includes?.("voice_segment_upload_v1")),
        );
      }
      // Addressed to the conversation that produced it, exactly as turn states
      // are. A refusal is decided by a backstop that waits for the server to
      // stop working on the turn, which can be twenty seconds — long enough
      // for the owner to have given up and opened a new conversation, and an
      // apology for the old one landing in the new one reads as that one being
      // broken too. Older servers send no pc_id; theirs still arrive.
      if ((msg.type === "transcript" || msg.type === "transcript_audio")
          && ((msg.pc_id && msg.pc_id !== peerConnectionId) || !acceptsTranscriptEvent(msg))) {
        return;
      }
      if (handleDurableAssistantMessage(msg, dataChannel)) return;
      // Legacy attachment frames carry the words as well.
      if (msg.type === "transcript_audio" && msg.text && !transcriptEventInSnapshot(msg)) {
        persistTranscriptEvent(msg);
        if (!upgradePersistedMessage(msg.role, msg.text, msg)) {
          addMessage(msg.role, msg.text, msg.language, msg);
        }
      }
      if (msg.type === "transcript" && msg.text) {
        if (msg.role === "user") {
          const cid = msg.client_turn_id || msg.turn_id;
          const rowId = Number.isSafeInteger(msg.id) ? msg.id : (Number.isSafeInteger(msg.row_id) ? msg.row_id : null);
          if (cid && rowId !== null && thisPageOwedClientTurnIds.has(cid)) {
            noteOwedUserRowId(cid, rowId);
          }
        }
        if (msg.role === "user" && !msg.turn_id) captureRuntime.noteStored(msg.session_id ?? openSessionId);
        // Keep the pending voice placeholder as the live send-order anchor even
        // when the settled voice transcript carries presentation_seq, because a
        // later typed bubble's live echo may not carry a presentation_seq yet.
        const waiting = msg.role === "user" && msg.turn_id
          ? waitingAudioTurnBubble(msg.turn_id) : null;
        const sentAt = waiting ? document.createComment("sent") : null;
        if (sentAt) waiting.before(sentAt);
        // The acknowledgement is the settlement, but the words are its proof:
        // a turn whose words reached the screen has been heard out and worked
        // on, whatever became of the acknowledgement frame itself — which load
        // has been seen to lose. Settle from the evidence in hand: the waiting
        // bubble drops and the turn's copy lets go, exactly as an accepted
        // acknowledgement would have settled it.
        if (msg.role === "user" && msg.turn_id) {
          captureRuntime.intake(msg.session_id ?? openSessionId, msg.turn_id);
          serverHeldAudioTurns.add(msg.turn_id);
          const outbox = audioTurnOutbox.get(msg.turn_id);
          const sessionId = msg.session_id || openSessionId;
          if (outbox && msg.modality === "voice") {
            watchDurableVoiceReply(msg.turn_id, sessionId, outbox.pendingSince ?? performance.now());
          }
          if (!settleDurableAudioTranscript(msg.turn_id, msg.session_id)) {
            settleAcceptedAudioTurn(msg.turn_id, { keepFirstRender: durableVoiceNotices.has(msg.turn_id) });
          }
          if (waiting?.isConnected) waiting.remove();
        }
        const isTypedTranscript =
          msg.role === "user" &&
          msg.modality !== "voice" &&
          !msg.has_audio &&
          !msg.turn_id;
        if (!transcriptEventInSnapshot(msg) && !upgradePersistedMessage(msg.role, msg.text, msg)
            && (!isTypedTranscript || !reconcileTypedEcho(
              msg.text,
              msg.language,
              msg.id ?? msg.row_id ?? null,
              msg.session_id ?? null,
              dataChannel,
              msg.presentation_seq ?? null,
              msg.client_turn_id ?? null,
            ))) {
          const added = addMessage(msg.role, msg.text, msg.language, msg);
          placeSettledTranscript(added, sentAt, msg.presentation_seq);
        }
        persistTranscriptEvent(msg);
        sentAt?.remove();
        // The reply is the turn ending, whether or not anything narrated the
        // middle of it. A server that reports no turn states still lands here.
        if (msg.role !== "user") Turn.complete();
      }
      // Addressed to the conversation that produced it: a state in flight when
      // the peer was replaced must not land on whatever turn is current now.
      if (msg.type === "turn" && msg.pc_id === peerConnectionId) {
        Turn.report(msg.state, msg.reason);
      }
      if (msg.type === "turn_waiting") {
        handleTurnWaiting(msg);
      }
      if (msg.type === "session") {
        if (!renderSessionFrame(msg)) return;
        captureRuntime.allowStream(dataChannel, msg.capabilities,
          Boolean(msg.resumed || msg.turns?.length || msg.voice_intakes?.length || msg.publication_watermark > 0));
      }
      if (msg.type === "session" && Reconnect.recovering && !channelAwaitsItsName(dataChannel)) Reconnect.stop();
      if (msg.type === "presence") noteLivePresence(msg.state);
      if (msg.type === "presence" && window.Companion) {
        Companion.setServerPresence(msg.state);
        syncReplyPlaying();
      }
      // Not a verdict — the server has the whole recording and is working on
      // it. Enough to stop asking, and enough to stop the bubble blaming a
      // connection that has just done its job; never enough to let go, because
      // nothing about "I have it" survives the channel it arrived on.
      if (msg.type === "audio_turn_received" && msg.turn_id) {
        noteAudioTurnReceived(msg.turn_id);
      }
      if (msg.type === "audio_turn_ack" && msg.turn_id) {
        if (audioTurnOutbox.get(msg.turn_id)?.ledger && msg.status !== "retryable"
          && msg.reason !== "incomplete") return;
        if (msg.status === "accepted") {
          // The server has this turn durably stored. Stop holding it: a later drop
          // can no longer lose it, and a reconnect must not resend what is saved.
          if (msg.acceptance === "durable_audio") {
            settleDurablyAcceptedAudioTurn(msg.turn_id, msg.session_id);
          } else {
            settleAcceptedAudioTurn(msg.turn_id);
          }
        } else if (msg.status === "rejected") {
          settleRejectedAudioTurn(msg.turn_id, msg.reason, msg.quiet === true);
        } else if (msg.status === "retryable") {
          const keptFor = audioTurnOutbox.get(msg.turn_id)?.sessionId;
          if (msg.reason === "conversation_deleted" && keptFor) {
            noteKeptConversation(keptFor, {title: "", deleted: true});
          }
          noteAudioTurnReceived(msg.turn_id);
          if (msg.reason === "conversation_deleted") settleUndeliveredAudioTurn(msg.turn_id);
          else sendAudioTurnLater(msg.turn_id);
        }
      }
      if (msg.type === "audio_turn_outcome") applyVoiceIntakeOutcome(msg);
      if (msg.type === "answer_landed") {
        const landing = landingFromMessage(msg);
        if (landing) void showLanding(landing, dataChannel);
      }
    };
    // Both halves of the transport, reported as they are. What they add up to
    // is the machine's decision, not this file's.
    const observeChannel = () => {
      if (pc !== connection || channel !== dataChannel) return;
      Transport.observe({ channel: dataChannel.readyState });
    };
    dataChannel.onclose = () => {
      for (const playout of activeLivePlayouts.values()) {
        if (playout.dataChannel === dataChannel) playout.wasInterrupted = true;
      }
      clearAudioTurnAckDeadlinesForChannel(dataChannel);
      telemetry.enqueue({ name: "data_channel_state", outcome: "disconnected" });
      queueMicrotask(observeChannel);
      // A live peer can keep its dead channel, so waiting for its state to move
      // leaves the owner's conversation gone until they ask again.
      if (
        pc === connection
        && channel === dataChannel
        && !intentionalConnections.has(connection)
      ) {
        Reconnect.schedule(() => {
          // A live attempt owns the wire; racing it supersedes a peer that may
          // be about to carry. Its own failure path retries if it truly dies.
          if (connectionAttempt) {
            console.info("[recovery] skipped dc-close retry: an attempt is in flight");
            return;
          }
          void startConversation().catch(observeConnectionRejection);
        });
      }
    };

    connection.ontrack = (event) => {
      if (pc !== connection) return;
      botAudioPrimeToken = null;
      delete botAudio.dataset.priming;
      botAudio.removeAttribute("src");
      botAudio.srcObject = event.streams[0];
      applySpeaker();
      if (event.track?.kind === "audio") {
        event.track.addEventListener("mute", () => {
          if (pc === connection && botAudio.srcObject === event.streams[0]) noteLivePlayoutStopped();
        });
      }
      listenForBotAudio(event.streams[0]);
      if (!isHardLocked()) {
        const playback = botAudio.play();
        if (playback) {
          playback.catch(() => telemetry.enqueue({
            name: "playback_failure", outcome: "error",
          }));
        }
      }
      event.track?.addEventListener?.("unmute", playLiveReplies);
    };
    connection.onsignalingstatechange = () => {
      telemetry.enqueue({
        name: "signaling_state",
        outcome: signalingOutcome(connection.signalingState),
      });
    };
    connection.oniceconnectionstatechange = () => {
      telemetry.enqueue({
        name: "ice_state",
        outcome: connectionOutcome(connection.iceConnectionState),
      });
      if (connection === pc) Reconnect.progress();
    };
    connection.onconnectionstatechange = () => {
      const state = connection.connectionState;
      if (["failed", "disconnected", "closed"].includes(state)) interruptLivePlayout(connection);
      console.info(`[peer] state=${state}`);
      telemetry.enqueue({ name: "peer_state", outcome: connectionOutcome(state) });
      if (state === "connected") {
        if (!peerConnectedAt.has(connection)) {
          peerConnectedAt.set(connection, Date.now());
          // A message that waited for this peer now waits for its channel. A
          // replaced peer is closed first, so only the current one connects.
          if (
            connection === pc
            && dataChannel.readyState === "connecting"
            && (
              queuedMessages.some(queuedMessageBelongsToOpenSession)
              || [...audioTurnOutbox.values()].some(entry => !belongsElsewhere(entry))
              || hasNativeReleasedTurn()
            )
          ) {
            connectUnlessChannelIsOpening();
          }
          // With nothing waiting on it, it is given an attempt's whole silence.
          else setTimeout(() => recoverUnopenedChannel(dataChannel), Reconnect.STALL_MS);
        }
        startStatsSampling(connection);
        void telemetry.flush();
      } else if (state === "disconnected") {
        stopStatsSampling(connection, false);
      } else if (["failed", "closed"].includes(state)) {
        stopStatsSampling(connection, true);
      }
      if (
        ["failed", "disconnected", "closed"].includes(state)
        && !intentionalConnections.has(connection)
        && !disconnectedConnections.has(connection)
      ) {
        disconnectedConnections.add(connection);
        telemetry.enqueue({ name: "disconnect", outcome: "error" });
      }
      if (connection !== pc) return;
      Reconnect.progress();
      // Listening is a promise about the channel, not the peer: a connected
      // peer whose channel never opened can hear nothing, and saying so wore
      // a solid ring over a dead conversation for four field minutes.
      if (state === "connected" && dataChannel.readyState === "open") {
        advertiseControlReady();
      }
      // A connection the owner ended is not an outage to announce.
      if (intentionalConnections.has(connection)) return;
      // Only a peer that is carrying again — connected AND channel open —
      // ends the recovery (the channel's own onopen handles the usual order,
      // where the peer connects first). One that dropped starts a recovery
      // before anything is said about it. The retry takes no options: it
      // wants the conversation now on screen, and a repeated `newSession`
      // would open a second empty one each time.
      const startOver = () => {
        // A live attempt owns the wire; racing it supersedes a peer that may
        // be about to carry (gate m36). If it truly died, its own failure
        // path retries.
        if (connectionAttempt) {
          console.info("[recovery] skipped replacement: an attempt is in flight");
          return;
        }
        void startConversation().catch(observeConnectionRejection);
      };
      // A peer says `disconnected` for every stalled run of packets — a Wi-Fi
      // roam, an ICE consent refresh, a machine too busy for a beat — and most
      // of them come back on their own. Replacing one at the first sign of it
      // is not free: the server reads a new connection as the owner arriving
      // again and tears down the answer it was speaking, so a second of silence
      // on the wire was costing a whole reply. So the teardown waits a moment,
      // and only the teardown: the recovery is armed at the drop as it always
      // was.
      const rebuildUnlessItComesBack = () => {
        const quietFor = Date.now() - quietSince;
        if (
          connection === pc
          && connection.connectionState === "disconnected"
          && quietFor < QUIET_PEER_GRACE_MS
        ) {
          quietPeerGrace = setTimeout(() => {
            quietPeerGrace = null;
            if (connection !== pc || intentionalConnections.has(connection)) return;
            if (
              connection.connectionState === "connected"
              && dataChannel.readyState === "open"
            ) return;
            startOver();
          }, QUIET_PEER_GRACE_MS - quietFor);
          return;
        }
        startOver();
      };
      const forgetTheGrace = () => {
        if (quietPeerGrace === null) return;
        clearTimeout(quietPeerGrace);
        quietPeerGrace = null;
      };
      if (["failed", "disconnected", "closed"].includes(state)) {
        if (state !== "disconnected") forgetTheGrace();
        if (state === "disconnected" && quietSince === 0) quietSince = Date.now();
        // Arranged before the drop is published: published alone it reads, and is
        // announced, as a failure nobody is repairing.
        Reconnect.schedule(
          state === "disconnected" ? rebuildUnlessItComesBack : startOver,
        );
      }
      // Publish the peer and channel atomically before ending recovery.
      // `Reconnect.stop()` clears `recovering`; doing that against stale
      // disconnected facts transiently announces FAILED on a live peer.
      Transport.observe({ peer: state, channel: dataChannel.readyState });
      if (state === "connected" && dataChannel.readyState === "open") {
        forgetTheGrace();
        if (!channelAwaitsItsName(dataChannel)) Reconnect.stop();
      }
      if (state === "connected") quietSince = 0;
    };

    enterStage(attempt, "offer_creation");
    const offer = await connection.createOffer();
    await connection.setLocalDescription(offer);
    requireCurrentConnectionAttempt(attempt);

    // Trickle: post the offer immediately instead of waiting out ICE gathering,
    // which is what used to hold the whole connect path behind a relay
    // allocation. Candidates are gathered and sent afterwards over the
    // dedicated endpoint, and the no-relay decision moves to its own timer once
    // the answer proves the server has the offer.
    const offerQuery = new URLSearchParams();
    if (opts.sessionId) {
      offerQuery.set("session", opts.sessionId);
    } else {
      if (opts.newSession) {
        offerQuery.set("new_session", "1");
        if (conversationLeftForNew) offerQuery.set("left", conversationLeftForNew);
      }
      // A conversation this offer opens is had with the owner's pick; one it
      // resumes keeps its own, whatever is sent.
      const persona = window.Companion?.pickedPersona?.();
      if (persona) offerQuery.set("persona", persona);
    }
    const offerUrl = `/api/offer${String(offerQuery) ? `?${offerQuery}` : ""}`;
    enterStage(attempt, "offer_request");
    // Stamped per attempt, so the answer-leg telemetry measures the offer that
    // was actually answered rather than the whole wait for a server to come up.
    const answer = await postOfferUntilTheServerIsUp(
      offerUrl,
      connection.localDescription,
      attempt,
      () => { offerPostedAt = performance.now(); },
    );
    requireCurrentConnectionAttempt(attempt);
    answeredPeerId = answer.pc_id;
    if (opts.newSession) conversationLeftForNew = null;
    setPeerConnection(answer.pc_id);
    if (opts.sessionId && answer.session_id !== opts.sessionId) {
      rehomeQueuedMessages(opts.sessionId, answer.session_id || null, answer.pc_id);
    } else if (
      answer.session_id
      && pendingReplacementPeerId !== null
      && answer.pc_id !== pendingReplacementPeerId
    ) {
      abandonRehomedQueuedMessages();
    }
    const transcript = await transcriptForOffer(answer);
    requireCurrentConnectionAttempt(attempt);
    renderOfferTranscript(answer, transcript);
    renderKeptPublications();
    enterStage(attempt, "remote_description");
    await connection.setRemoteDescription(answer);
    // Flush candidates BEFORE the post-answer abort guard, not after it. The
    // answer is proof the server holds this peer, so wired candidates must be
    // posted even if the attempt is superseded a moment later: the server keeps
    // the pending peer, and a dropped candidate here is what left the peer with
    // no remote candidates and the connection to fail at remote_description.
    // Setting trickleFlushed first also lets the live-candidate listener (above)
    // post immediately instead of buffering a second time.
    tricklePcId = answer.pc_id;
    candidateDispatcher = createCandidateDispatcher(connection, tricklePcId);
    trickleFlushed = true;
    for (const candidate of pendingIceCandidates) {
      candidateDispatcher.enqueue(candidate);
    }
    pendingIceCandidates = [];

    requireCurrentConnectionAttempt(attempt);

    if (micTrack) void reconcileMicInputPolicy();
    else if (voiceMicrophoneEnabled) void requestVoiceMicrophone();

    // No-relay check now runs after the answer, off the critical path. The
    // budget still bounds how long a network with no reachable relay is given
    // before the attempt fails visibly.
    // Advance the stage BEFORE the wait so a no-relay failure surfaces under its
    // own label (`ice_gathering`) instead of the prior `remote_description`,
    // which is what attribution (and future RETRYABLE_CAUSES keying) reads.
    enterStage(attempt, "ice_gathering");
    await waitForIceGathering(connection, attempt.controller.signal);
    requireCurrentConnectionAttempt(attempt);

    $("connect").hidden = true;
    $("controls").hidden = false;
    Transport.observe({
      peer: connection.connectionState,
      channel: dataChannel.readyState,
    });
    applySpeaker();
    connected = true;
    const stages = formatTimeline(attempt);
    console.info(
      `[connection attempt ${attempt.id} connected]`
      + (stages ? ` stages: ${stages}` : ""),
    );
  } finally {
    if (!connected) {
      cleanupConnectionAttempt(connection, dataChannel, answeredPeerId);
    }
  }
}

const VOICE_UPLOAD_BARRIER_MS = 2000;
const inFlightVoiceUploads = new Set();
const inFlightStreamUploads = new Map();
const waitingVoiceTurns = new Map();

function registerInFlightStreamUpload(turnId, session, owner) {
  if (!turnId || inFlightStreamUploads.has(turnId)) return;
  let resolve;
  const promise = new Promise((done) => {
    resolve = done;
  });
  const entry = {
    sessionId: session || null,
    ownershipToken: session ? null : (owner ?? conversationOwnershipToken),
    promise,
  };
  inFlightVoiceUploads.add(entry);
  inFlightStreamUploads.set(turnId, { entry, resolve });
}

function resolveInFlightStreamUpload(turnId) {
  const active = inFlightStreamUploads.get(turnId);
  if (!active) return;
  inFlightStreamUploads.delete(turnId);
  inFlightVoiceUploads.delete(active.entry);
  active.resolve();
}

function matchingInFlightVoiceUploads() {
  return [...inFlightVoiceUploads]
    .filter((item) => {
      if (openSessionId !== null) {
        return (
          item.sessionId === openSessionId ||
          (item.sessionId === null &&
            item.ownershipToken === conversationOwnershipToken)
        );
      }
      return (
        item.sessionId === null &&
        item.ownershipToken === conversationOwnershipToken
      );
    })
    .map((item) => item.promise);
}

function unansweredTypedBubbles(chat) {
  const messages = [...chat.querySelectorAll(".msg.user, .msg.assistant")];
  let lastAssistant = -1;
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i].classList.contains("assistant")) {
      lastAssistant = i;
      break;
    }
  }
  const tailUsers = messages.slice(lastAssistant + 1).filter((el) => el.classList.contains("user"));
  const explicitTyped = tailUsers.filter((el) => el.dataset.typedTurn === "true");
  if (explicitTyped.length > 0) return explicitTyped;
  return tailUsers.filter(
    (el) =>
      !el.dataset.clientTurnId &&
      !el.dataset.audioTurnPending &&
      !el.dataset.voiceStorageFull &&
      !el.dataset.voiceRecoveryUnavailable &&
      !el.querySelector("audio, .voice-player"),
  );
}

function findWaitingAnchor(chat, turnKey, entry) {
  if (entry.turnId != null) {
    const byId = [...chat.querySelectorAll(".msg.user")].find(
      (el) => el.dataset.turnId === String(entry.turnId),
    );
    if (byId) return { anchor: byId, deferred: false };
  }
  if (
    entry.anchor?.isConnected &&
    entry.anchor.parentNode === chat &&
    (!entry.anchor.dataset.turnId ||
      entry.turnId == null ||
      entry.anchor.dataset.turnId === String(entry.turnId))
  ) {
    return { anchor: entry.anchor, deferred: false };
  }
  const claimed = new Set();
  for (const [otherKey, other] of waitingVoiceTurns.entries()) {
    if (otherKey !== turnKey && other.anchor) claimed.add(other.anchor);
  }
  const unanswered = unansweredTypedBubbles(chat);
  const eligible = unanswered.filter(
    (el) =>
      !claimed.has(el) &&
      (!el.dataset.turnId || el.dataset.turnId === String(entry.turnId)),
  );
  if (entry.text) {
    const byText = eligible.filter((el) => el.textContent === entry.text);
    if (byText.length === 1) return { anchor: byText[0], deferred: false };
    if (byText.length > 1) return { anchor: null, deferred: true };
  }
  const echoed = eligible.filter((el) => el.dataset.echoReceived === "true");
  if (
    echoed.length === 1 &&
    !eligible.some((el) => el !== echoed[0] && el.textContent === echoed[0].textContent)
  ) {
    return { anchor: echoed[0], deferred: false };
  }
  if (echoed.length > 1 && entry.turnId == null) return { anchor: echoed[0], deferred: false };
  if (eligible.length === 1) return { anchor: eligible[0], deferred: false };
  // Multiple unbound typed bubbles remain and no row_id or unique text match exists yet:
  // defer the per-bubble subline until the echo supplies the authoritative row_id rather
  // than attaching the waiting label to the wrong question.
  if (eligible.length > 1) return { anchor: null, deferred: true };
  if (unanswered.length > 0) return { anchor: unanswered[unanswered.length - 1], deferred: false };
  const userBubbles = [...chat.querySelectorAll(".msg.user")];
  return {
    anchor: userBubbles.length > 0 ? userBubbles[userBubbles.length - 1] : null,
    deferred: false,
  };
}

function syncWaitingVoiceIndicator() {
  if (openSessionId !== null) {
    for (const [key, entry] of waitingVoiceTurns.entries()) {
      if (entry.sessionId && entry.sessionId !== openSessionId) {
        waitingVoiceTurns.delete(key);
      }
    }
  }
  const existingNodes = [
    ...document.querySelectorAll(".msg-waiting-subline[data-turn-waiting='true']"),
  ];
  if (waitingVoiceTurns.size === 0) {
    for (const node of existingNodes) node.remove();
    setStatus("");
    return;
  }
  const label = I18n.t("waitingForVoice");
  setStatus(label);
  const chat = $("chat");
  if (!chat) return;
  const byKey = new Map();
  for (const node of existingNodes) {
    const key = node.dataset.waitingTurnKey;
    if (key && waitingVoiceTurns.has(key) && !byKey.has(key)) {
      byKey.set(key, node);
    } else {
      node.remove();
    }
  }
  for (const [turnKey, entry] of waitingVoiceTurns.entries()) {
    const resolved = findWaitingAnchor(chat, turnKey, entry);
    if (resolved.deferred) {
      entry.anchor = null;
      byKey.get(turnKey)?.remove();
      continue;
    }
    const anchor = resolved.anchor;
    entry.anchor = anchor;
    const subline = byKey.get(turnKey) || document.createElement("div");
    subline.className = "msg-waiting-subline";
    subline.dataset.turnWaiting = "true";
    subline.dataset.waitingTurnKey = turnKey;
    subline.setAttribute("role", "status");
    subline.textContent = label;
    if (anchor && anchor.parentNode === chat) {
      if (anchor.nextElementSibling !== subline) {
        anchor.insertAdjacentElement("afterend", subline);
      }
    } else if (!subline.isConnected) {
      chat.appendChild(subline);
    }
  }
}

function handleTurnWaiting(msg) {
  if (msg.session_id && openSessionId && msg.session_id !== openSessionId) {
    return;
  }
  const turnKey = msg.turn_id != null ? String(msg.turn_id) : "current";
  if (msg.reason === "voice_transcribing") {
    const prev = waitingVoiceTurns.get(turnKey);
    waitingVoiceTurns.set(turnKey, {
      sessionId: msg.session_id || openSessionId || null,
      turnId: msg.turn_id ?? null,
      text: typeof msg.text === "string" && msg.text ? msg.text : prev?.text || null,
      anchor: prev?.anchor || null,
    });
    Turn.report("transcribing", "voice_transcribing");
    syncWaitingVoiceIndicator();
    return;
  }
  if (msg.turn_id != null) {
    waitingVoiceTurns.delete(turnKey);
  } else {
    waitingVoiceTurns.clear();
  }
  syncWaitingVoiceIndicator();
}

function makeTextClientTurnId() {
  return typeof crypto?.randomUUID === "function"
    ? `webrtc-text:${crypto.randomUUID().replace(/-/g, "")}`
    : `webrtc-text:${Date.now().toString(16)}${Math.random().toString(16).slice(2)}`;
}

function sendText(value = $("text").value, waiting = null, existingClientTurnId = null) {
  const text = typeof value === "string" ? value.trim() : "";
  if (!text || !isActiveChannel()) return;
  const clientTurnId = existingClientTurnId || makeTextClientTurnId();
  rememberBounded(thisPageOwedClientTurnIds, clientTurnId);
  const pendingUploads = !waiting ? matchingInFlightVoiceUploads() : [];
  if (!waiting && pendingUploads.length > 0) {
    const queued = drawQueuedMessage(text);
    $("text").value = "";
    const entry = {
      text,
      clientTurnId,
      sessionId: openSessionId,
      ownershipToken: conversationOwnershipToken,
      rehomedFrom: openSessionId === null ? pendingReplacementSessionId : null,
      bubble: queued,
      waitingUploadBarrier: true,
    };
    queuedMessages.push(entry);
    const hasSegmentedBarrier = [...inFlightVoiceUploads].some(
      (item) => item.segmented === true && pendingUploads.includes(item.promise),
    );
    const barrierBudgetMs = hasSegmentedBarrier ? 60_000 : VOICE_UPLOAD_BARRIER_MS;
    Promise.race([
      Promise.allSettled(pendingUploads),
      new Promise((resolve) => setTimeout(resolve, barrierBudgetMs)),
    ]).then(() => {
      entry.waitingUploadBarrier = false;
      if (
        entry.sessionId === null &&
        openSessionId !== null &&
        entry.ownershipToken === conversationOwnershipToken
      ) {
        entry.sessionId = openSessionId;
      }
      if (isActiveChannel()) {
        flushQueuedMessages();
      }
    });
    return true;
  }
  // Typed input must not silently mute the reply. Pin the server to the
  // speaker control's current state before the ordered user_text message.
  sendSpeakerOverride();
  channel.send(JSON.stringify({ type: "user_text", text, client_turn_id: clientTurnId }));
  expectSpokenReply(clientTurnId);
  Turn.send(); // typed turns skip capture: the text exists, then it is away
  // A message that waited already has its place in the transcript; drawing a
  // second one would show the owner their sentence twice for being patient.
  const element = waiting || addMessage("user", text, null, null, null, { scroll: true });
  element.removeAttribute("data-queued");
  element.dataset.typedTurn = "true";
  element.dataset.awaitingEcho = "true";
  element.dataset.rtcSubmissionId = clientTurnId;
  const pending = {
    text,
    clientTurnId,
    element,
    sessionId: openSessionId,
    ownershipToken: conversationOwnershipToken,
    channel,
    timer: null,
  };
  pending.timer = setTimeout(() => {
    const idx = pendingTypedEchoes.indexOf(pending);
    if (idx >= 0) pendingTypedEchoes.splice(idx, 1);
    element.removeAttribute("data-awaiting-echo");
    if (!element.dataset.turnId && element.dataset.echoReceived !== "true") {
      element.dataset.echoTimedOut = "true";
    }
    telemetry.enqueue({ name: "transcript_echo_timeout", outcome: "timeout" });
  }, 30000);
  pendingTypedEchoes.push(pending);
  if (pendingTypedEchoes.length > 20) {
    clearTimeout(pendingTypedEchoes.shift().timer);
  }
  // The server echo later supplies the authoritative language without duplicating it.
  // Never clear the composer when sending an already-queued message; the user may be
  // typing their next sentence while an upload barrier or reconnect resolves.
  if (!waiting) {
    $("text").value = "";
  }
  return true;
}

function drawQueuedMessage(text) {
  const element = addMessage("user", text, null, null, null, { scroll: true });
  element.dataset.queued = "true";
  return element;
}

/* Held rather than refused.
 *
 * The moment after a connection drops is exactly when someone finishes the
 * sentence they were in the middle of, and a therapy app that discards it is
 * doing the opposite of its job. It joins the transcript straight away marked
 * as waiting, because a message that vanishes on submit reads as one that was
 * lost.
 */
function queueMessage(value, existingClientTurnId = null) {
  const text = typeof value === "string" ? value.trim() : "";
  if (!text) return false;
  const clientTurnId = existingClientTurnId || makeTextClientTurnId();
  rememberBounded(thisPageOwedClientTurnIds, clientTurnId);
  queuedMessages.push({
    text,
    clientTurnId,
    sessionId: openSessionId,
    ownershipToken: conversationOwnershipToken,
    rehomedFrom: openSessionId === null ? pendingReplacementSessionId : null,
    bubble: drawQueuedMessage(text),
  });
  $("text").value = "";
  return true;
}

function flushQueuedMessages() {
  const waiting = [];
  let blockedSessionOrder = false;
  for (let index = 0; index < queuedMessages.length; ) {
    const entry = queuedMessages[index];
    if (
      entry.sessionId === null &&
      openSessionId !== null &&
      entry.ownershipToken === conversationOwnershipToken
    ) {
      entry.sessionId = openSessionId;
    }
    if (queuedMessageBelongsToOpenSession(entry)) {
      if (entry.waitingUploadBarrier || blockedSessionOrder) {
        blockedSessionOrder = true;
        index += 1;
        continue;
      }
      waiting.push(entry);
      queuedMessages.splice(index, 1);
      continue;
    }
    index += 1;
  }
  for (const entry of waiting) {
    const bubble = entry.bubble?.isConnected && entry.bubble.hasAttribute("data-queued")
      ? entry.bubble
      : null;
    sendText(entry.text, bubble, entry.clientTurnId || null);
  }
}

// Trying again is only honest where it can work. A refused permission lives in
// browser chrome we cannot reach, and a device that is gone does not come back
// on a timer — retrying either is theatre the owner waits through. An offline
// phone waits for its network (`Reconnect` holds the retry until then).
const RETRYABLE_CAUSES = new Set([
  Transport.CAUSES.DEVICE_OFFLINE,
  Transport.CAUSES.SERVER_UNREACHABLE,
  Transport.CAUSES.CALLS_BLOCKED,
]);

/* Which of the ways this can go wrong it went.
 *
 * The stage the attempt died at carries most of the answer: the same
 * `NotAllowedError` means a refused microphone while we are asking for one and
 * something else entirely anywhere after that.
 */
// What the operating system actually thinks of the microphone, when it will
// say. A granted permission means a getUserMedia failure was not a refusal —
// distinguishing the two is the whole difference between "allow the microphone"
// and "something is using it". Returns null where the query is unsupported
// (Safari rejects it for microphone), leaving the error name as the only guide.
async function micPermissionState() {
  try {
    const status = await navigator.permissions?.query({ name: "microphone" });
    return status?.state ?? null; // "granted" | "prompt" | "denied" | null
  } catch {
    return null;
  }
}

// Ask for the voice microphone only while the page is visible and unlocked.
function waitForPageVisible(signal) {
  if (document.visibilityState === "visible") return Promise.resolve();
  return new Promise((resolve, reject) => {
    const abort = () => {
      cleanup();
      reject(new DOMException("Connection attempt superseded", "AbortError"));
    };
    const settle = () => {
      if (document.visibilityState !== "visible") return;
      cleanup();
      resolve();
    };
    const cleanup = () => {
      document.removeEventListener("visibilitychange", settle);
      signal?.removeEventListener("abort", abort);
    };
    if (signal?.aborted) return abort();
    document.addEventListener("visibilitychange", settle);
    signal?.addEventListener("abort", abort, { once: true });
  });
}

function waitForPageUncovered(signal) {
  return new Promise((resolve, reject) => {
    const abort = () => {
      cleanup();
      reject(new DOMException("Connection attempt superseded", "AbortError"));
    };
    const settle = () => {
      cleanup();
      resolve();
    };
    const cleanup = () => {
      document.removeEventListener("therapy:uncovered", settle);
      signal?.removeEventListener("abort", abort);
    };
    if (signal?.aborted) return abort();
    document.addEventListener("therapy:uncovered", settle);
    signal?.addEventListener("abort", abort, { once: true });
  });
}

let voiceMicrophoneRequest = null;
let voiceMicrophoneEnabled = false;
let voiceCaptureWasLive = false;

function abandonVoiceMicrophoneRequest() {
  voiceMicrophoneRequest?.controller.abort();
  voiceMicrophoneRequest = null;
}

function cancelVoiceMicrophoneRequest() {
  abandonVoiceMicrophoneRequest();
  window.Companion?.setMicrophoneNotice?.(null);
}

function revokeVoiceInput() {
  clearPendingVoiceAdmission();
  cancelVoiceMicrophoneRequest();
}

function prepareVoiceInput() {
  if (hangUpInProgress()) return false;
  if (!pc && !connectionAttempt) void startConversation().catch(observeConnectionRejection);
  // A press still waiting for its microphone reaches for the server once it has it
  // (`applyNativeInput`): replacing the peer now would end the press.
  else if (!captureGraph?.ledger?.waitingForMicrophone) Reconnect.now();
  captureGraph?.resume();
  return true;
}

function startVoiceInput() {
  return prepareVoiceInput() ? requestVoiceMicrophone() : Promise.resolve(false);
}

function requestVoiceMicrophone(admission = null, {quiet = false} = {}) {
  if (voiceMicrophoneRequest) {
    if (voiceMicrophoneRequest.admission !== admission) voiceMicrophoneRequest.admission = null;
    return voiceMicrophoneRequest.ready;
  }
  if (micTrack?.readyState === "live") return Promise.resolve(true);
  const controller = new AbortController();
  const {signal} = controller;
  const request = {controller, ready: null, admission};
  voiceMicrophoneRequest = request;
  if (!quiet) window.Companion?.setMicrophoneNotice?.("starting");
  request.ready = (async () => {
    try {
      if (document.visibilityState !== "visible") await waitForPageVisible(signal);
      if (isHardLocked()) {
        await waitForPageUncovered(signal);
      }
      if (signal.aborted) return false;
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true },
      });
      const microphoneDeliveredUs = captureClockUs();
      const track = stream.getAudioTracks()[0];
      if (signal.aborted || track?.readyState !== "live") {
        for (const track of stream.getTracks()) track.stop();
        if (signal.aborted) return false;
        throw new Error("Microphone did not provide a live audio track");
      }
      request.stream = stream;
      request.microphoneGrantedUs = microphoneDeliveredUs;
      micTrack = track;
      // A headset pulled out ends its microphone: the one that is left takes its place.
      track.addEventListener("ended", () => { if (micTrack === track) dropSilentMicrophone(); }, {once: true});
      track.addEventListener("mute", () => {
        if (micTrack === track && document.hidden) {
          backgroundMicInterrupted = true;
          // If the OS mutes the microphone mid-recording in the background, cut the
          // affected capture cleanly into a draft instead of silently splicing on unmute.
          if (window.VoiceDock?.isLatched?.() || nativeGesture !== null) {
            window.VoiceDock?.endGestureForLifecycle?.();
            retireNativeCapture({failed: false});
          }
        }
      });
      track.addEventListener("unmute", () => {
        if (micTrack === track) backgroundMicInterrupted = false;
      });
      voiceMicrophoneEnabled = true;
      telemetry.enqueue({ name: "media_permission", outcome: "granted" });
      playLiveReplies();
      const capture = setupAudioCapture(stream, microphoneDeliveredUs);
      startMicLevel(stream);
      const routing = reconcileMicInputPolicy();
      if (pushToTalk) await capture;
      const routed = await routing;
      if (signal.aborted) return false;
      if (routed === "failed") {
        window.Companion?.setMicrophoneNotice?.("microphone_unavailable", "starting");
        return false;
      }
      if (!captureGraph?.ledger?.waitingForMicrophone) {
        window.Companion?.setMicrophoneNotice?.(null, "starting");
      }
      return true;
    } catch (error) {
      if (signal.aborted) return false;
      const permission = await micPermissionState();
      if (signal.aborted) return false;
      const denied = ["NotAllowedError", "SecurityError"].includes(error?.name)
        && permission !== "granted";
      telemetry.enqueue({ name: "media_permission", outcome: "denied" });
      voiceMicrophoneEnabled = false;
      if ($("hands-free")?.getAttribute("aria-pressed") === "true") $("hands-free").click();
      window.Companion?.setMicrophoneNotice?.(
        denied ? "microphone_denied" : "microphone_unavailable",
        undefined,
        { missing: error?.name === "NotFoundError" && matchMedia("(pointer: fine)").matches },
      );
      return false;
    } finally {
      if (voiceMicrophoneRequest === request) voiceMicrophoneRequest = null;
    }
  })();
  return request.ready;
}

function connectionCause(error, attempt) {
  if (navigator.onLine === false) return Transport.CAUSES.DEVICE_OFFLINE;
  const stage = error?.stage || attempt.stage || "unknown";
  const reason = error?.cause || error;
  if (stage === "microphone") {
    const refused = ["NotAllowedError", "SecurityError"].includes(reason?.name);
    // A permission the OS reports as granted is not a refusal, whatever the
    // error was named — a backgrounded tab or a busy device, not the owner
    // saying no. Calling that "denied" sends them to allow what is allowed.
    return refused && reason?.micPermission !== "granted"
      ? Transport.CAUSES.MICROPHONE_DENIED
      : Transport.CAUSES.MICROPHONE_UNAVAILABLE;
  }
  if (["peer_setup", "offer_creation", "offer_request", "ice_gathering"].includes(stage)) {
    // Gathering a reachable candidate is part of reaching the server; failing
    // to (no relay) is a server we could not reach, not a call that was blocked.
    return Transport.CAUSES.SERVER_UNREACHABLE;
  }
  // Past the offer, so we and the server found each other; whatever refused to
  // carry the call sits between the two ends.
  return Transport.CAUSES.CALLS_BLOCKED;
}

// 423 is a locked sign-in and 401 a signed-out one, not a server we could not
// reach. The account gate owns that screen; the conversation waits for the unlock.
function refusedBySignIn(error) {
  return [401, 423].includes(error?.cause?.status);
}

function reportConnectionFailure(error, attempt) {
  if (refusedBySignIn(error)) {
    console.info(`[connection attempt ${attempt.id} refused: sign-in ${error.cause.status}]`);
    error.reported = true;
    Reconnect.stop();
    conversationWaitsForUnlock = true;
    Transport.observe({ peer: null, channel: null, cause: null });
    return;
  }
  const cause = connectionCause(error, attempt);
  const stage = error?.stage || attempt.stage || "unknown";
  console.error(
    `[connection attempt ${attempt.id} failed at ${stage}]`,
    error,
  );
  if (stage !== "microphone") {
    telemetry.enqueue({ name: "data_channel_state", outcome: "error" });
  }
  error.reported = true;
  if (!RETRYABLE_CAUSES.has(cause)) {
    // Nothing will retry this: end the recovery now so the specific cause
    // reaches FAILED instead of waiting out the alarm as a generic DEGRADED.
    Reconnect.stop();
  }
  // Most of these come back on their own, and the ones that do are not news.
  // Retrying before saying anything is what keeps the banner worth reading.
  if (RETRYABLE_CAUSES.has(cause)) {
    Reconnect.schedule(() => {
      // A live attempt owns the wire; racing it supersedes a peer that may
      // be about to carry. This is the delayed-retry twin of the guard at
      // the peer-state handlers.
      if (connectionAttempt) {
        console.info("[recovery] skipped delayed retry: an attempt is in flight");
        return;
      }
      void startConversation(
        attempt.options || {}, attempt.conversationIntent,
      ).catch(observeConnectionRejection);
    });
  }
  // An attempt that ran out of road is a failed transport, whether or not a
  // peer ever reached a state of its own. Saying so is the machine's to
  // trigger, not this function's: a failure it is still recovering from has
  // not reached the owner's attention yet.
  Transport.observe({ peer: "failed", cause });
}

class ConnectionAttemptError extends Error {
  constructor(stage, cause) {
    super(`Connection failed at ${stage}`, { cause });
    this.name = "ConnectionAttemptError";
    this.stage = stage;
    this.reported = false;
  }
}

function switchesConversation(opts) {
  return Boolean(
    opts.newSession || (opts.sessionId && opts.sessionId !== openSessionId),
  );
}

function revokeConversationIntent() {
  revokeVoiceInput();
  voiceMicrophoneEnabled = false;
  voiceCaptureWasLive = false;
  conversationIntentSequence += 1;
  setConversationOwnershipToken(crypto.randomUUID());
  // A turn still waiting in the conversation left behind is not the next one's.
  if (sendingNativeTurn !== null && Turn.state === Turn.STATES.SENDING) Turn.reset();
  sendingNativeTurn = null;
  Reconnect.stop();
  cancelConnectionAttempt();
}

function conversationIntentFor(opts) {
  const switches = switchesConversation(opts);
  return {
    ownershipToken: switches
      ? crypto.randomUUID()
      : conversationOwnershipToken,
    sequence: conversationIntentSequence,
  };
}

function explicitConversationTargetFor(opts) {
  if (opts.newSession) return "new";
  return opts.sessionId ? `session:${opts.sessionId}` : null;
}

function ownerConversationIntentFor(opts) {
  const explicitTarget = explicitConversationTargetFor(opts);
  if (
    explicitTarget?.startsWith("session:")
    && connectionAttempt?.target === explicitTarget
  ) {
    return connectionAttempt.conversationIntent;
  }
  if (switchesConversation(opts)) revokeConversationIntent();
  return conversationIntentFor(opts);
}

function startConversation(opts = {}, conversationIntent = null) {
  if (
    conversationIntent !== null
    && conversationIntent.sequence !== conversationIntentSequence
  ) {
    console.info("[conversation] ignored revoked deferred intent");
    return Promise.resolve();
  }
  conversationIntent ??= ownerConversationIntentFor(opts);
  // A voice gesture can arrive after the answer names a fresh conversation but
  // before its microphone settles. It is activation of that attempt, not a
  // request to replace target `new` with the newly learned session id.
  if (connectionAttempt && !opts.sessionId && !opts.newSession) {
    return connectionAttempt.promise;
  }
  // Activation resumes what is being read. Falling through to the resumable
  // session would open a different conversation than the one on screen — and
  // a conversation the owner started that nothing has named yet is still one
  // they are sitting in, so it asks for another new one rather than reaching
  // back for the conversation they had just left.
  let connectOptions = opts;
  if (!opts.sessionId && !opts.newSession) {
    if (openSessionId) connectOptions = { ...opts, sessionId: openSessionId };
    else if (freshConversationWanted) connectOptions = { ...opts, newSession: true };
    else if (resumableSessionId) {
      connectOptions = { ...opts, sessionId: resumableSessionId };
      abandonRehomedQueuedMessages();
    } else if (window.Sessions?.hasPendingEnd()) {
      // The server can still auto-resume a conversation until its finalizer commits.
      connectOptions = { ...opts, newSession: true };
    }
  }
  if (connectOptions.newSession) freshConversationWanted = true;
  const target = explicitConversationTargetFor(connectOptions) ?? "auto";
  if (connectionAttempt?.target === target) return connectionAttempt.promise;
  const switchesConversation = (
    conversationIntent.ownershipToken !== conversationOwnershipToken
  );
  cancelConnectionAttempt();
  if (peerConnectionId) {
    if (captureGraph?.ledger?.waitingForMicrophone) window.VoiceDock?.endGestureForLifecycle();
    window.Companion?.setMicrophoneNotice?.(null, "not-ready");
  }
  // An outage is many attempts. What is being said meanwhile keeps its one microphone, and a
  // microphone nobody is using is not opened again for each: only for a server that answers.
  const repairing = Reconnect.recovering && !switchesConversation;
  const listening = localCaptureDemanded();
  const keepLiveBackgroundMic = document.hidden && voiceMicrophoneEnabled && micTrack?.readyState === "live" && !switchesConversation;
  disconnectConversation(false, {
    conversationEnded: switchesConversation,
    keepMicrophone: (repairing && listening) || keepLiveBackgroundMic,
    cutParked: switchesConversation,
  });
  resumeAudioCaptureGraph();
  const attempt = {
    id: ++connectionAttemptSequence,
    target,
    options: opts, // preserves owner intent when a transport retry is normalized
    conversationIntent,
    controller: new AbortController(),
    stage: "initializing",
    startedAt: performance.now(),
    timeline: [{ stage: "initializing", at: 0 }],
    promise: null,
  };
  connectionAttempt = attempt;
  Reconnect.started();
  // Immediate feedback: the button yields to the status line right away;
  // it only comes back if the connection attempt fails.
  $("connect").hidden = true;
  attempt.promise = connect(connectOptions, attempt, conversationIntent)
    .catch((err) => {
      if (err?.name === "AbortError") throw err;
      const failure = err instanceof ConnectionAttemptError
        ? err
        : new ConnectionAttemptError(attempt.stage || "unknown", err);
      if (connectionAttempt === attempt) reportConnectionFailure(failure, attempt);
      throw failure;
    })
    .finally(() => {
      if (connectionAttempt === attempt) connectionAttempt = null;
      // The microphone request runs independently of the peer. Only its last, idle owner may release it.
      if (attempt.id !== connectionAttemptSequence || pc || !pushToTalk || localCaptureDemanded()
        || pendingVoiceAdmission || pendingLedgerPress || captureActive || (!micTrack && !voiceMicrophoneRequest)) return;
      cancelVoiceMicrophoneRequest();
      micTrack?.stop();
      micTrack = null;
      stopMicLevel();
      if (stoppingTurns.length || nativeRows.size) captureTeardownDeferred = true;
      else teardownAudioCapture({ closeGraph: true });
    });
  if (voiceMicrophoneEnabled && (!repairing || listening)) void requestVoiceMicrophone();
  return attempt.promise;
}

function observeConnectionRejection(error) {
  if (error?.name === "AbortError" || error?.reported) return;
  console.error("[unreported connection rejection]", error);
}

$("connect").addEventListener("click", () => {
  Reconnect.stop(); // the owner has taken over; our schedule is not theirs
  void startConversation().catch(observeConnectionRejection);
});
document.addEventListener("therapy:text-submit", (event) => {
  primePlaybackElements();
  const text = event.detail?.text;
  const trimmed = typeof text === "string" ? text.trim() : "";
  if (!trimmed) return;
  const clientTurnId = makeTextClientTurnId();
  rememberBounded(thisPageOwedClientTurnIds, clientTurnId);
  if (sendText(trimmed, null, clientTurnId)) return;
  if (!queueMessage(trimmed, clientTurnId)) return;
  connectUnlessChannelIsOpening();
});
$("history").addEventListener("click", () => setHistoryVisible(true));
moreButton.addEventListener("click", () => { void openMoreSheet(); });
window.TherapyMore?.setMenuOpener?.(openMoreSheet, moreButton);
document.addEventListener("therapy:voice-timing", () => {
  if (isActiveChannel()) channel.send(JSON.stringify({ type: "voice_timing" }));
});
document.addEventListener("therapy:crisis-country", () => {
  window.CrisisResources?.announce?.(channel);
});
$("model-close").addEventListener("click", () => setWorkspaceVisible(false));
// Escape leaves the screen as its close button does, once nothing opened over it is left to take the key.
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || event.defaultPrevented || workspace.hidden) return;
  if (document.querySelector(".sheet.show, dialog[open]")) return;
  $("model-close").click();
});

async function api(path, options = {}) {
  const send = path === "/api/turn" ? fetchWithCrisisCountry : fetch;
  const response = await send(path, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detailMessage = typeof payload.detail === "string"
      ? payload.detail
      : payload.detail?.message || `Request failed (${response.status})`;
    const error = new Error(detailMessage);
    error.status = response.status;
    error.detail = payload.detail;
    error.code = typeof payload.code === "string" ? payload.code : null;
    throw error;
  }
  return payload;
}

const PREFERRED_VOICE_MODE_KEY = "therapy.voiceMode";

function preferredVoiceMode() {
  try {
    return localStorage.getItem(PREFERRED_VOICE_MODE_KEY) === "hands-free"
      ? "hands-free"
      : "hold-to-talk";
  } catch {
    return "hold-to-talk";
  }
}

function setPreferredVoiceMode(mode) {
  const next = mode === "hands-free" ? "hands-free" : "hold-to-talk";
  try { localStorage.setItem(PREFERRED_VOICE_MODE_KEY, next); } catch { /* Storage unavailable. */ }
  return next;
}

async function openMoreSheet({ focusId = null, returning = false } = {}) {
  const sheet = globalThis.Sheet;
  if (!sheet?.open) {
    openCrisisResources({ inline: true });
    return;
  }
  const nav = window.TherapyMore;
  const run = nav ? nav.beginMenu({ returning, focusReturn: moreButton }) : 1;
  if (nav && !run) return;
  const push = knownPushState();
  const conversation = I18n.t("menuGroupConversation");
  const voice = I18n.t("menuGroupVoice");
  const look = I18n.t("menuGroupApp");
  const account = I18n.t("menuGroupAccount");
  const signedIn = window.TherapyAccountGate?.signedIn === true;
  const settings = new Map(window.ConversationSettings.rows("", { switches: true }).map((row) => [row.id,
    Object.hasOwn(row, "on") ? { ...row, toggle: () => window.ConversationSettings.flip(row.id, api) } : row]));
  const setting = (id, group) => (settings.has(id) ? [{ ...settings.get(id), group }] : []);
  const options = [
    { id: "memory", label: I18n.t("memories"), description: I18n.t("memoryDesc"), group: "" },
    { id: "reflections", label: I18n.t("reachingOut"), description: I18n.t("reflectionsDesc"), group: "" },
    {
      id: "notifications",
      label: I18n.t("proactiveReflections"),
      // The row is notifications and their schedule; the badge is push on this device, and says so.
      value: I18n.t({ on: "pushBadgeOn", off: "pushBadgeOff", blocked: "pushBadgeBlocked" }[push]
        || PUSH_STATE_KEYS[push]),
      badge: { on: "positive", blocked: "warn", "home-screen": "accent" }[push] || "muted",
      // The badge is push on this device: the line under it says what that means for check-ins.
      description: I18n.t({
        on: "menuPushOn", off: "menuPushOff", blocked: "notificationsBlockedDesc",
      }[push] || "notificationsDesc"),
      group: "",
    },
    { id: "crisis", label: I18n.t("crisisResources"), description: I18n.t("crisisResourcesDesc"), group: "" },
    {
      id: "language",
      label: I18n.t("replyLanguage"),
      // Named as its sheet names them: each language in itself, never as a bare code.
      value: { es: "Español", en: "English", pt: "Português" }[langSelect.value] || I18n.t("automatic"),
      group: conversation,
    },
    {
      id: "style",
      label: I18n.t("conversationStyle"),
      ...(conversationStyle === null
        ? {} : { value: I18n.t(CONVERSATION_STYLE_LABELS[conversationStyle][0]) }),
      description: I18n.t("conversationStyleDesc"),
      group: conversation,
    },
    ...setting("memory-search", conversation),
    ...(peerConnectionId || resumableSessionId ? [{
      id: "end",
      label: I18n.t("endConversation"),
      description: I18n.t("endConversationDesc"),
      group: conversation,
    }] : []),
    {
      id: "interface",
      label: I18n.t("appLanguage"),
      value: { es: "Español", en: "English", pt: "Português" }[I18n.locale()],
      group: look,
    },
    {
      id: "appearance",
      label: I18n.t("appearance"),
      value: I18n.t(window.Appearance.mode === "light" ? "appearanceLight" : "appearanceDark"),
      group: look,
    },
    ...setting("reading-comfort", look),
    {
      id: "companion-animal",
      label: I18n.t("companionAnimal"),
      value: I18n.t(window.Companion?.companionAnimal?.() === "dogs" ? "companionDogs" : "companionCats"),
      group: look,
    },
    ...(window.Companion?.isHolidayWindow?.() ? [{
      id: "seasonal-portraits",
      label: I18n.t("seasonalPortraits"),
      value: I18n.t(window.Companion.seasonalPortraitsEnabled() ? "soundOn" : "soundOff"),
      group: look,
    }] : []),
    {
      id: "voice-mode",
      label: I18n.t("voiceMode"),
      value: I18n.t(preferredVoiceMode() === "hands-free" ? "voiceModeHandsFree" : "voiceModeHold"),
      group: voice,
    },
    ...setting("voice", voice),
    ...setting("voice-speed", voice),
    // On or off is switched here, in the row: no sheet to open for a choice of two.
    {
      id: "sound",
      label: I18n.t("recordingSound"),
      description: I18n.t("recordingSoundDesc"),
      on: window.Cues?.sound === true,
      toggle: () => (window.Cues.sound = !window.Cues.sound),
      group: voice,
    },
    // Only where the browser can vibrate at all: elsewhere the switch would turn on and do nothing.
    ...(typeof navigator.vibrate === "function" ? [{
      id: "haptic",
      label: I18n.t("recordingHaptic"),
      description: I18n.t("recordingHapticDesc"),
      on: window.Cues?.haptic === true,
      toggle: () => {
        window.Cues.haptic = !window.Cues.haptic;
        // A preview, so the owner feels at once whether this phone can buzz.
        if (window.Cues.haptic) window.Cues.buzzPreview();
        return window.Cues.haptic;
      },
      group: voice,
    }] : []),
    window.TherapyProfile.row("profile", account),
    ...((window.TherapyAccountGate?.deviceUnlock?.() ?? null) !== null ? [{
      id: "device-unlock",
      label: I18n.t("deviceUnlock"),
      value: I18n.t(window.TherapyAccountGate.deviceUnlock() ? "soundOn" : "soundOff"),
      group: account,
    }] : []),
    { id: "your-data", label: I18n.t("yourData"), description: I18n.t("yourDataDesc"), group: account },
    ...(window.TherapyAccountGate?.owner === true && window.OwnerAccounts ? [{
      id: "owner-accounts",
      label: I18n.t("ownerAccounts"),
      description: I18n.t("ownerAccountsDesc"),
      group: account,
    }] : []),
    {
      id: "debug",
      label: I18n.t("debugNotices"),
      description: I18n.t("debugNoticesDesc"),
      on: voiceDebugOn(),
      toggle: () => {
        setVoiceDebugNotices(!voiceDebugOn());
        return voiceDebugOn();
      },
      group: I18n.t("menuGroupAdvanced"),
    },
    // Leaving comes last, in a block of its own.
    ...(signedIn ? [{ id: "sign-out", label: I18n.t("signOut"), group: "" }] : []),
  ];
  if (window.AppUpdate?.isAvailable()) {
    options.unshift({
      id: "update",
      label: I18n.t("updateReady"),
      value: I18n.t("refreshApp"),
      badge: "accent",
      group: "",
    });
  }
  options.push(...window.ConversationSettings.extensionRows());
  const choice = await sheet.open(
    {
      title: I18n.t("more"),
      options,
      cancelLabel: I18n.t("close"),
    },
    { focusReturn: moreButton, focusId },
  );
  nav?.endMenuSheet?.();
  if (choice === null) {
    nav?.exit?.();
    return;
  }
  if (choice === "update") {
    nav?.exit?.({ unwindHistory: false });
    await window.AppUpdate?.applyManualRefresh();
    return;
  }
  if (choice === "end") {
    nav?.exit?.();
    await endConversation();
    return;
  }
  if (choice === "sign-out") {
    nav?.exit?.({ unwindHistory: false });
    try {
      if (await window.TherapyAccountGate.signOut() === false) return;
      conversationStyle = null;
      confirmedConversationStyle = null;
      conversationStyleUserSet = confirmedConversationStyleUserSet = false;
    } catch (error) {
      nav?.exit?.({ unwindHistory: true });
      console.error("[sign-out failed]", error);
      Toast.show({ message: I18n.t("requestFailed"), duration: 6000, noticeKey: "request-failed" });
    }
    return;
  }
  const launch = (id, fn, opts) => (nav?.launchSection ? nav.launchSection(id, fn, opts) : fn());
  if (choice === "notifications") {
    await launch("notifications", openPushSettings);
    return;
  }
  const openWorkspace = (tab) => () => {
    setWorkspaceVisible(true);
    window.MemorySurface?.select(tab);
  };
  if (choice === "reflections") { await launch("reflections", openWorkspace("outreach")); return; }
  if (choice === "memory") { await launch("memory", openWorkspace("memories")); return; }
  if (choice === "your-data") { await launch("your-data", openWorkspace("data")); return; }
  if (choice === "crisis") { await launch("crisis", () => openCrisisResources()); return; }
  if (choice === "owner-accounts") { await launch("owner-accounts", () => window.OwnerAccounts.open()); return; }
  if (choice === "language") { await launch("language", openLanguageSheet, { isSubSheet: true }); return; }
  if (choice === "style") { await launch("style", openConversationStyleSheet, { isSubSheet: true }); return; }
  if (choice === "interface") { await launch("interface", openInterfaceLanguageSheet, { isSubSheet: true }); return; }
  if (choice === "appearance") { await launch("appearance", openAppearanceSheet, { isSubSheet: true }); return; }
  if (choice === "voice-mode") { await launch("voice-mode", openVoiceModeSheet, { isSubSheet: true }); return; }
  if (choice === "device-unlock") { await launch("device-unlock", openDeviceUnlockSheet, { isSubSheet: true }); return; }
  if (choice === "companion-animal") {
    await launch("companion-animal", openCompanionAnimalSheet, { isSubSheet: true });
    return;
  }
  if (choice === "seasonal-portraits") {
    await launch("seasonal-portraits", openSeasonalPortraitsSheet, { isSubSheet: true });
    return;
  }
  if (window.TherapyProfile.isControl(choice)) {
    await launch(choice, () => window.TherapyProfile.choose(choice), { isSubSheet: choice !== "profile" });
    return;
  }
  if (window.ConversationSettings.isControl?.(choice)) {
    await launch(choice, () => window.ConversationSettings.choose(choice, api), { isSubSheet: true });
    return;
  }
  if (typeof choice === "string" && choice.startsWith("extension:")) {
    await launch(choice, () => window.ConversationSettings.choose(choice, api));
    return;
  }
  nav?.exit?.();
}

let crisisOpenAttempt = 0;

if (globalThis.Sheet?.keepDialogFocus) {
  globalThis.Sheet.keepDialogFocus($("crisis-resources"));
} else {
  const dialog = $("crisis-resources");
  dialog.addEventListener("keydown", (event) => {
    if (event.key !== "Tab" || document.activeElement?.closest("dialog:modal") !== dialog) return;
    const close = dialog.querySelector(".dialog-close");
    const directory = dialog.querySelector("#crisis-fallback a");
    if (document.activeElement !== (event.shiftKey ? close : directory)) return;
    event.preventDefault();
    (event.shiftKey ? directory : close).focus();
  });
}

function openCrisisResources({ inline = false } = {}) {
  const dialog = $("crisis-resources");
  if (!dialog.open) {
    window.TherapyMore?.attachBack?.(dialog, {
      header: dialog.querySelector(".dialog-head") || dialog,
    });
  }
  const attempt = ++crisisOpenAttempt;
  const showFallback = () => {
    if (attempt !== crisisOpenAttempt) return;
    for (const field of dialog.querySelectorAll(
      '#crisis-country-settings, #crisis-country, label[for="crisis-country"], #crisis-country-status',
    )) field.hidden = true;
    $("crisis-contacts").replaceChildren();
    $("crisis-deployment-text").textContent = "";
    $("crisis-regional-emergency").textContent = "";
    $("crisis-local-emergency").hidden = false;
    $("crisis-fallback").hidden = false;
    if (!dialog.open) dialog.showModal();
  };

  try {
    const opened = window.CrisisResources?.open?.({ inline });
    if (!dialog.open) showFallback();
    void Promise.resolve(opened).catch(() => {
      if (dialog.open) showFallback();
    });
  } catch {
    showFallback();
  }
}

async function openMoreSubSheet(config) {
  if (window.TherapyMore?.openSectionSheet) {
    return window.TherapyMore.openSectionSheet(config);
  }
  const choice = await Sheet.open(config);
  return { choice, outcome: choice === null ? "cancel" : "selected" };
}

async function openVoiceModeSheet() {
  const current = preferredVoiceMode();
  const { choice, outcome } = await openMoreSubSheet({
    title: I18n.t("voiceMode"),
    subtitle: I18n.t("voiceModeDesc"),
    options: [
      {
        id: "hold-to-talk",
        label: I18n.t("voiceModeHold"),
        description: I18n.t("voiceModeHoldDesc"),
        selected: current === "hold-to-talk",
      },
      {
        id: "hands-free",
        label: I18n.t("voiceModeHandsFree"),
        description: I18n.t("voiceModeHandsFreeDesc"),
        selected: current === "hands-free",
      },
    ],
    cancelLabel: I18n.t("cancel"),
  });
  if (outcome !== "selected" || choice === null) return outcome;
  setPreferredVoiceMode(choice);
  return outcome;
}

async function openDeviceUnlockSheet() {
  const gate = window.TherapyAccountGate;
  const on = gate.deviceUnlock() === true;
  const { choice, outcome } = await openMoreSubSheet({
    title: I18n.t("deviceUnlock"),
    subtitle: I18n.t("deviceUnlockDesc"),
    options: [
      { id: "on", label: I18n.t("soundOn"), selected: on },
      { id: "off", label: I18n.t("soundOff"), selected: !on },
    ],
    cancelLabel: I18n.t("cancel"),
  });
  if (outcome !== "selected" || choice === null || (choice === "on") === on) return outcome;
  if (await gate.setDeviceUnlock(choice === "on")) return outcome;
  // The gate has a question of its own on the screen, so the menu does not come back over it.
  window.TherapyMore?.exit?.();
  return "cancel";
}

async function openCompanionAnimalSheet() {
  if (!window.Companion?.setCompanionAnimal) return "cancel";
  const animal = window.Companion.companionAnimal();
  const { choice, outcome } = await openMoreSubSheet({
    title: I18n.t("companionAnimal"),
    options: [
      { id: "cats", label: I18n.t("companionCats"), selected: animal === "cats",
        avatar: window.Companion.animalPortrait("cats") },
      { id: "dogs", label: I18n.t("companionDogs"), selected: animal === "dogs",
        avatar: window.Companion.animalPortrait("dogs") },
    ],
    cancelLabel: I18n.t("cancel"),
  });
  if (outcome === "selected" && choice !== null) window.Companion.setCompanionAnimal(choice);
  return outcome;
}

async function openSeasonalPortraitsSheet() {
  if (!window.Companion?.setSeasonalPortraits) return "cancel";
  const on = window.Companion.seasonalPortraitsEnabled();
  const { choice, outcome } = await openMoreSubSheet({
    title: I18n.t("seasonalPortraits"),
    subtitle: I18n.t("seasonalPortraitsDesc"),
    options: [
      { id: "on", label: I18n.t("soundOn"), selected: on },
      { id: "off", label: I18n.t("soundOff"), selected: !on },
    ],
    cancelLabel: I18n.t("cancel"),
  });
  if (outcome === "selected" && choice !== null) window.Companion.setSeasonalPortraits(choice === "on");
  return outcome;
}

async function openConversationStyleSheet() {
  const { choice, outcome } = await openMoreSubSheet({
    title: I18n.t("conversationStyle"),
    subtitle: I18n.t("conversationStyleDesc"),
    options: Object.entries(CONVERSATION_STYLE_LABELS).map(([id, [label, description]]) => ({
      id, label: I18n.t(label), description: I18n.t(description), selected: id === conversationStyle,
    })),
    cancelLabel: I18n.t("cancel"),
  });
  if (outcome === "selected" && choice !== null) await chooseConversationStyle(choice);
  return outcome;
}

async function openLanguageSheet() {
  // Each language in its own name, as the app-language sheet lists them.
  const choices = [
    ["", I18n.t("automatic")],
    ["es", "Español"],
    ["en", "English"],
    ["pt", "Português"],
  ];
  const { choice, outcome } = await openMoreSubSheet({
    title: I18n.t("replyLanguage"),
    subtitle: I18n.t("languageAnytime"),
    options: choices.map(([id, label]) => ({
      id: id || "auto",
      label,
      ...(id ? {} : { description: I18n.t("replyAutoDesc") }),
      selected: langSelect.value === id,
    })),
    cancelLabel: I18n.t("cancel"),
  });
  if (outcome !== "selected" || choice === null) return outcome;
  const language = choice === "auto" ? "" : choice;
  langSelect.value = language;
  window.AccountPrefs.set("replyLanguage", language);
  sendReplyLanguage();
  return outcome;
}

// The interface language, a separate axis from the reply language above: someone
// may want a Portuguese app that still answers in English. `I18n.setLocale`
// already persists the choice and re-renders every labelled element; the control
// was the only missing half.
async function openInterfaceLanguageSheet() {
  const current = I18n.locale();
  const { choice, outcome } = await openMoreSubSheet({
    title: I18n.t("appLanguage"),
    subtitle: I18n.t("appLanguageDesc"),
    // Each language names itself, so someone who cannot read the current UI can
    // still find their own; these endonyms are deliberately not translated.
    options: [
      { id: "es", label: "Español", selected: current === "es" },
      { id: "en", label: "English", selected: current === "en" },
      { id: "pt", label: "Português", selected: current === "pt" },
    ],
    cancelLabel: I18n.t("cancel"),
  });
  if (outcome !== "selected" || choice === null) return outcome;
  I18n.setLocale(choice);
  return outcome;
}

async function openAppearanceSheet() {
  const current = window.Appearance.mode;
  const { choice, outcome } = await openMoreSubSheet({
    title: I18n.t("appearance"),
    options: [
      { id: "light", label: I18n.t("appearanceLight"), selected: current === "light" },
      { id: "dark", label: I18n.t("appearanceDark"), selected: current === "dark" },
    ],
    cancelLabel: I18n.t("cancel"),
  });
  if (outcome === "selected" && choice !== null) window.Appearance.mode = choice;
  return outcome;
}

async function endConversation() {
  conversationInterruptedByHide = false;
  conversationWaitsForUnlock = false;
  const sequence = ++conversationSwitchSequence;
  window.Companion?.setConversationSwitching?.(true);
  captureRuntime?.cutoffParked();
  const endedScreenSessionId = openSessionId;
  const endedScreenToken = conversationOwnershipToken;
  const finalizedSessionId = peerConnectionId ? null : resumableSessionId;
  clearQueuedMessagesForEnd(endedScreenSessionId, endedScreenToken, finalizedSessionId);
  revokeConversationIntent();
  try {
    if (peerConnectionId) {
      await disconnectVoice({ ended: true });
    } else if (resumableSessionId) {
      await api(`/api/sessions/${encodeURIComponent(resumableSessionId)}/finalize`, {
        method: "POST",
      });
    }
    resumableSessionId = null;
    window.Sessions?.markEnded(finalizedSessionId ?? endedScreenSessionId);
    freshConversationWanted = false;
    // Whatever was waiting was addressed to the conversation just ended, and
    // delivering it into the next one would put it in front of the wrong reader.
    clearQueuedMessagesForEnd(endedScreenSessionId, endedScreenToken, finalizedSessionId);
    resetTranscript();
    Toast.show({ message: I18n.t("conversationEnded"), duration: 4000 });
    await refreshConnectLabel();
    await window.Sessions?.refresh();
  } catch (error) {
    console.error("[end conversation failed]", error);
    const message = I18n.t("requestFailed");
    setStatus(message, "idle");
    Toast.show({
      message, duration: 6000, noticeKey: "connection-failed",
    });
  } finally {
    if (sequence === conversationSwitchSequence) {
      window.Companion?.setConversationSwitching?.(false);
    }
  }
}

// Hang the live peer up, and treat a voice runtime that is away as hung up.
// It answers 503 for the seconds after a restart and for every rebuild the
// watchdog does, and in every one of them the peer this is ending went with it
// — so there is nothing left to end and nothing the owner could act on. So is a server
// nobody reaches: it lets the peer go by itself. Any other refusal is still a refusal and still stops whatever asked for this.
async function hangUpTheLivePeer() {
  try {
    await disconnectVoice();
  } catch (error) {
    if (!Reconnect.mayPass(error)) throw error;
  }
}

async function runConversationSwitch(action, { targetSessionId = null } = {}) {
  conversationInterruptedByHide = false;
  conversationWaitsForUnlock = false;
  const sequence = ++conversationSwitchSequence;
  window.Companion?.setConversationSwitching?.(true, { targetSessionId });
  captureRuntime?.cutoffParked();
  try {
    if (peerConnectionId) await hangUpTheLivePeer();
    if (sequence !== conversationSwitchSequence) return;
    setWorkspaceVisible(false);
    await action();
  } catch (error) {
    if (sequence !== conversationSwitchSequence || error?.name === "AbortError") return;
    if (error?.reported) return;
    console.error("[conversation switch failed]", error);
    const message = I18n.t("connectionFailed");
    setStatus(message, "mic-off");
    Toast.show({
      message, duration: 6000, noticeKey: "connection-failed",
    });
  } finally {
    if (sequence === conversationSwitchSequence) {
      window.Companion?.setConversationSwitching?.(false);
    }
  }
}

function switchConversation(options) {
  const conversationIntent = ownerConversationIntentFor(options);
  return runConversationSwitch(
    () => startConversation(options, conversationIntent),
    { targetSessionId: typeof options?.sessionId === "string" ? options.sessionId : null },
  );
}

document.addEventListener("therapy:session-open", (event) => {
  const sessionId = event.detail?.sessionId;
  if (typeof sessionId !== "string") return;
  const keptPermit = event.detail?.deliverKept === true ? {session: sessionId} : null;
  const focusTurnId = event.detail?.focusTurnId ?? null;
  const startVoice = event.detail?.startVoice === true;
  const autoPlayTurnId = event.detail?.autoPlayTurnId ?? null;
  keptOpen = keptPermit;
  if (sessionId !== openSessionId) revokeConversationIntent();
  setHistoryVisible(false);
  void runConversationSwitch(() => {
    resumableSessionId = null;
    conversationLeftForNew = null;
    return readConversation(sessionId, { keptPermit, focusTurnId, startVoice, autoPlayTurnId });
  }, { targetSessionId: sessionId });
});
document.addEventListener("therapy:session-deleted", (event) => {
  const sessionId = event.detail?.sessionId;
  if (typeof sessionId === "string") noteKeptConversation(sessionId, {title: "", deleted: true});
});
document.addEventListener("therapy:persona-picked", () => {
  if (conversationSettled() || (!peerConnectionId && !connectionAttempt)) return;
  void switchConversation({ newSession: true });
});
document.addEventListener("therapy:session-new", () => {
  conversationLeftForNew = openSessionId ?? conversationLeftForNew;
  keptOpen = null;
  void switchConversation({ newSession: true });
});
document.addEventListener("therapy:session-end-live", () => { void endConversation(); });

async function afterVoiceStops(path, options) {
  try {
    await api("/api/data/destructive-readiness");
  } catch (error) {
    if (error.status === 409 && error.code === "drain_in_progress") throw error;
  }
  await hangUpTheLivePeer();
  for (let attempt = 0; attempt < 40; attempt += 1) {
    try {
      const result = await api(path, options);
      await VoiceStorage.reset();
      return result;
    } catch (error) {
      if (error.status !== 409 || error.code === "drain_in_progress" || attempt === 39) throw error;
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
  }
}

function textElement(tag, text, className = "") {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  return element;
}

function actionButton(label, action, className = "") {
  const button = textElement("button", label, className);
  button.type = "button";
  button.addEventListener("click", action);
  return button;
}

function iconActionButton(icon, label, className, action) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = className;
  button.setAttribute("aria-label", label);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.classList.add("icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#${icon}`);
  svg.appendChild(use);
  button.appendChild(svg);
  button.addEventListener("click", action);
  return button;
}

async function confirmSheet(title, description, label) {
  const choice = await Sheet.open({
    title,
    subtitle: description,
    options: [{ id: "confirm", label, tone: "danger-hard" }],
    cancelLabel: I18n.t("cancel"),
  });
  return choice === "confirm";
}

const pendingClaimMutations = new Map();
const claimEditors = new WeakMap();

function claimSelector(kind, claimId) {
  return `#memory-panel-memories [data-claim-kind="${kind}"][data-claim-id="${CSS.escape(String(claimId))}"]`;
}

function graphClaim(kind, claimId) {
  return (kind === "node" ? graphPayload?.nodes : graphPayload?.edges)?.find(claim => claim.id === claimId);
}

function markPendingClaim(item, pending) {
  item.inert = true;
  item.dataset.pendingAction = pending.action;
  if (pending.statement) item.querySelector(".claim-statement").textContent = pending.statement;
}

function syncPendingClaimDom(kind, claimId) {
  const pending = pendingClaimMutations.get(`${kind}:${claimId}`);
  for (const item of document.querySelectorAll(claimSelector(kind, claimId))) {
    if (pending) {
      markPendingClaim(item, pending);
      continue;
    }
    if (item.dataset.pendingAction === "edit") {
      const current = graphClaim(kind, claimId);
      if (current) item.querySelector(".claim-statement").textContent = MemorySurface.statement(current);
    }
    item.inert = false;
    delete item.dataset.pendingAction;
  }
}

async function timedClaimRequest(path, options) {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(new DOMException("Request timed out", "TimeoutError")), 15000);
  try {
    const result = await api(path, { ...options, signal: controller.signal });
    if (controller.signal.aborted) {
      throw controller.signal.reason || new DOMException("Request timed out", "TimeoutError");
    }
    return result;
  } finally {
    window.clearTimeout(timer);
  }
}

function deferClaimMutation(kind, claim, action, body = {}, restore = null, duplicate = null) {
  const key = `${kind}:${claim.id}`;
  if (!MemorySurface.current(kind, claim) || pendingClaimMutations.has(key)) return;
  const pending = { action, statement: action === "edit" ? body.statement : null };
  pendingClaimMutations.set(key, pending);
  syncPendingClaimDom(kind, claim.id);
  const releasePending = () => {
    if (pendingClaimMutations.get(key) !== pending) return;
    pendingClaimMutations.delete(key);
    syncPendingClaimDom(kind, claim.id);
  };
  const reconcile = () => {
    if (pendingClaimMutations.get(key) !== pending) return;
    // The graph settles the write even if another workspace request never returns.
    return new Promise((resolve, reject) => {
      loadWorkspace(false, null, () => {
        releasePending();
        resolve();
      }).then(resolve, reject);
    });
  };
  const undo = () => {
    releasePending();
    restore?.();
  };
  const plural = kind === "node" ? "nodes" : "edges";
  const suffix = ["confirm", "reject", "review"].includes(action) ? `/${action}` : "";
  const version = { expected_last_seen: claim.last_seen };
  if (action !== "review") version.expected_statement = claim.statement;
  const headers = { "Content-Type": "application/json", ...MemorySurface.accountHeaders() };
  MemorySurface.defer({
    message: I18n.t(action === "delete" ? "memoryForgotten" : "changePending"),
    undoLabel: I18n.t("undo"),
    duration: 5000,
    onUndo: undo,
    onConflict: () => loadWorkspace(),
    onExpire: async () => {
      try {
        await timedClaimRequest(`/api/graph/${plural}/${claim.id}${suffix}`, {
          method: action === "edit" ? "PATCH" : action === "delete" ? "DELETE" : "POST",
          headers, body: JSON.stringify({ ...body, ...version }),
        });
        await reconcile();
      } catch (error) {
        if (error.name === "AbortError" || error.name === "TimeoutError") await reconcile();
        throw error;
      } finally {
        releasePending();
      }
    },
    onError: (error) => {
      undo();
      if (error.code === "duplicate_claim" && duplicate) return duplicate();
      if (action !== "delete") return Toast.reportFailure(error);
      console.error("[memory forget failed]", error);
      Toast.show({ message: I18n.t("forgetFailed"), duration: 6000, noticeKey: "request-failed:forget" });
    },
  });
}

function memoryText(tag, key, className = "") {
  const element = textElement(tag, I18n.t(key), className);
  element.dataset.i18n = key;
  return element;
}

function memoryAction(key, action, className = "") {
  const button = actionButton(I18n.t(key), action, className);
  button.dataset.i18n = key;
  return button;
}

function memoryTypeKey(type) {
  return NODE_TYPES.includes(type) || EDGE_TYPES.includes(type) ? `memoryType_${type}` : "memoryOther";
}

const CLAIM_STATUS_LABELS = {
  observation: "statusObservation", proposed: "statusProposed",
  confirmed: "statusConfirmed", rejected: "statusRejected",
  superseded: "statusSuperseded", needs_revalidation: "statusNeedsRevalidation",
};
const REFLECTION_KIND_LABELS = {
  node: "reflectionKindClaim", edge: "reflectionKindConnection",
};
const REFLECTION_STATE_LABELS = {
  queued: "reflectionStateWaiting", delivered: "reflectionStateShown",
  snoozed: "reflectionStateSnoozed", confirmed: "reflectionStateConfirmed",
  rejected: "reflectionStateRejected", dismissed: "reflectionStateDismissed",
};
function claimSourceKey(source) {
  if (source === "conversation") return "inferredConversation";
  if (source === "ser") return "inferredVoice";
  if (source === "user-stated") return "statedByYou";
  return source === "inferred" || source === "distilled" ? "memoryInferred" : "memoryOther";
}

function claimRelationship(claim, nodeNames) {
  const endpoint = id => nodeNames.get(id) || I18n.t("missingEndpoint");
  return ` · ${endpoint(claim.src)} → ${endpoint(claim.dst)}`;
}

function renderClaim(claim, kind, nodeNames) {
  const item = document.createElement("article");
  item.className = "model-item";
  item.dataset.claimKind = kind;
  item.dataset.claimId = String(claim.id);
  const statement = textElement("strong", MemorySurface.statement(claim));
  statement.className = "claim-statement";
  const key = `${kind}:${claim.id}`;
  const isPending = () => pendingClaimMutations.has(key);
  // Statement and overflow share one row. Stacked full-width, the three
  // buttons made a single proposed claim about 380px tall.
  const head = document.createElement("div");
  head.className = "claim-head";
  head.append(statement);
  item.append(head);
  const pending = pendingClaimMutations.get(key);
  if (pending) markPendingClaim(item, pending);
  const meta = textElement("p", "", "meta");
  meta.append(
    memoryText("span", memoryTypeKey(claim.type), "claim-type"), " · ",
    memoryText("span", CLAIM_STATUS_LABELS[claim.status] || "memoryOther"), " · ",
    memoryText("span", claimSourceKey(claim.source)),
  );
  if (kind === "edge") {
    meta.append(textElement("span", claimRelationship(claim, nodeNames), "claim-relationship"));
  }
  item.append(meta);
  const detail = document.createElement("div");
  detail.className = "claim-detail";
  detail.hidden = true;
  const expandClaim = async () => {
    if (!detail.hidden) {
      detail.hidden = true;
      item.setAttribute("aria-expanded", "false");
      return;
    }
    detail.hidden = false;
    item.setAttribute("aria-expanded", "true");
    detail.setAttribute("aria-busy", "true");
    try {
      const plural = kind === "node" ? "nodes" : "edges";
      const payload = await api(`/api/graph/${plural}/${claim.id}`, { headers: MemorySurface.accountHeaders() });
      if (!MemorySurface.current(kind, claim) || detail.querySelector("textarea")) return;
      renderInlineClaimDetail(detail, payload, kind);
    } catch (error) {
      console.error("[claim detail load failed]", error);
      if (!detail.querySelector("textarea")) detail.replaceChildren(memoryText("p", "requestFailed"));
    } finally {
      detail.removeAttribute("aria-busy");
    }
  };
  const editClaim = ({ initialValue, noticeKey = "saveEditHint" } = {}) => {
    if (isPending() || item.querySelector(".claim-inline-editor")) return;
    const editor = document.createElement("div");
    editor.className = "claim-inline-editor";
    const input = document.createElement("textarea");
    input.maxLength = 2000;
    input.rows = 3;
    const initial = statement.textContent;
    input.value = initialValue ?? initial;
    input.dataset.i18nAria = "correctStatement";
    input.setAttribute("aria-label", I18n.t("correctStatement"));
    const controls = document.createElement("div");
    controls.className = "item-actions";
    const cancel = memoryAction("cancel", () => editor.remove());
    const save = memoryAction("save", async () => {
      const value = input.value.trim();
      if (!value || value === initial.trim() || value === claim.statement) {
        editor.remove();
        return;
      }
      detail.replaceChildren();
      detail.hidden = true;
      item.setAttribute("aria-expanded", "false");
      const account = window.TherapyAccountGate?.accountId;
      const locale = I18n.locale();
      deferClaimMutation(kind, claim, "edit", { statement: value }, null, () => {
        if (I18n.locale() !== locale || account !== window.TherapyAccountGate?.accountId) return;
        const current = graphClaim(kind, claim.id);
        if (!current || !MemorySurface.current(kind, current) || current.statement !== claim.statement
            || current.last_seen !== claim.last_seen) return;
        const liveItem = item.isConnected ? item : document.querySelector(claimSelector(kind, claim.id));
        if (!liveItem || liveItem.querySelector("textarea")) return;
        claimEditors.get(liveItem)?.({ initialValue: value, noticeKey: "duplicateClaim" });
      });
    }, "confirm");
    controls.append(save, cancel);
    editor.append(memoryText("p", noticeKey, "meta"), input, controls);
    detail.hidden = false;
    item.setAttribute("aria-expanded", "true");
    detail.replaceChildren(editor);
    input.focus();
  };
  claimEditors.set(item, editClaim);
  const deleteClaim = async () => {
    if (isPending()) return;
    const confirmed = await confirmSheet(
      I18n.t("deleteClaimQuestion"), I18n.t("deleteClaimDesc"), I18n.t("delete"),
    );
    if (!confirmed) return;
    deferClaimMutation(kind, claim, "delete");
  };
  const more = iconActionButton("i-more", I18n.t("more"), "claim-more", async () => {
    const choice = await Sheet.open({
      title: statement.textContent,
      options: [
        { id: "audit", label: I18n.t("audit") },
        { id: "edit", label: I18n.t("edit") },
        { id: "delete", label: I18n.t("delete"), tone: "danger" },
      ],
      cancelLabel: I18n.t("cancel"),
    });
    if (choice === "audit") await expandClaim();
    if (choice === "edit") editClaim();
    if (choice === "delete") await deleteClaim();
  });
  more.dataset.i18nAria = "more";
  head.append(more);
  // Confirm is filled in --positive rather than --accent: this page's one
  // accent-filled element is the active memory tab, and the queue's --warn
  // border already says "act here" without spending the budget again.
  if (claim.status === "observation") {
    const actions = document.createElement("div");
    actions.className = "item-actions claim-decide";
    const review = async decision => {
      if (isPending()) return;
      if (decision === "save" && !await MemorySurface.approve(claim)) return;
      deferClaimMutation(kind, claim, "review", { decision, statement: claim.statement });
    };
    actions.append(
      memoryAction("save", () => review("save"), "confirm"),
      memoryAction("decline", () => review("decline")),
      memoryAction("forget", deleteClaim),
    );
    item.append(actions);
  } else if (claim.status === "proposed" || claim.status === "needs_revalidation") {
    const actions = document.createElement("div");
    actions.className = "item-actions claim-decide";
    actions.append(
      memoryAction("confirm", async () => {
        if (!isPending() && await MemorySurface.approve(claim)) deferClaimMutation(kind, claim, "confirm");
      }, "confirm"),
      memoryAction("reject", () => {
        if (!isPending()) deferClaimMutation(kind, claim, "reject");
      }),
    );
    item.append(actions);
  }
  item.append(detail);
  MemorySurface.decorate(item, claim);
  item.tabIndex = 0;
  item.setAttribute("aria-expanded", "false");
  item.addEventListener("click", (event) => {
    if (event.target.closest("button, input, textarea, select, a")) return;
    void expandClaim();
  });
  item.addEventListener("keydown", (event) => {
    if (!["Enter", " "].includes(event.key) || event.target !== item) return;
    event.preventDefault();
    void expandClaim();
  });
  return item;
}

function renderInlineClaimDetail(root, payload, kind) {
  root.replaceChildren();
  const claim = payload[kind];
  const facts = document.createElement("dl");
  const date = (tag, value) => value
    ? memoryText(tag, window.DateGroups.group(value)) : textElement(tag, "—");
  for (const [label, value] of [
    ["type", memoryText("dd", memoryTypeKey(claim.type))],
    ["status", memoryText("dd", CLAIM_STATUS_LABELS[claim.status] || "memoryOther")],
    ["source", memoryText("dd", claimSourceKey(claim.source))],
    ["occurrences", textElement("dd", String(claim.n_auditable_occurrences ?? "—"))],
    ["firstSeen", date("dd", claim.first_seen)],
    ["lastSeen", date("dd", claim.last_seen)],
  ]) {
    facts.append(memoryText("dt", label), value);
  }
  const evidence = document.createElement("ul");
  for (const entry of payload.evidence || []) {
    if (entry.source_state && entry.source_state !== "active") {
      evidence.append(memoryText("li", "deletedEvidence"));
      continue;
    }
    const item = document.createElement("li");
    const source = entry.source_type === "conversation" ? "conversation" : claimSourceKey(entry.source_type);
    item.append(memoryText("span", source));
    if (entry.quote_text) MemorySurface.appendQuote(item, entry);
    evidence.append(item);
  }
  if (!evidence.children.length) evidence.append(memoryText("li", "noEvidence"));
  const lifecycle = document.createElement("ol");
  for (const event of payload.lifecycle || []) {
    const action = {
      observed: "statusObservation", direct_user_statement: "statedByYou",
    }[event.event_type] || `memoryEvent_${event.event_type}`;
    const item = document.createElement("li");
    item.append(
      date("span", event.created_at), ": ",
      memoryText("span", I18n.t(action) === action ? "memoryOther" : action), " → ",
      memoryText("span", CLAIM_STATUS_LABELS[event.to_status] || "memoryOther"),
    );
    lifecycle.append(item);
  }
  root.append(
    facts,
    memoryText("h4", "evidenceAndProvenance"),
    evidence,
    memoryText("h4", "lifecycle"),
    lifecycle,
  );
}

function renderGraphList(payload) {
  const nodes = $("model-nodes");
  const edges = $("model-edges");
  nodes.replaceChildren();
  edges.replaceChildren();
  const names = new Map(payload.nodes.map((node) => [node.id, MemorySurface.statement(node)]));
  appendGroupedClaims(nodes, payload.nodes, "node", names);
  appendGroupedClaims(edges, payload.edges, "edge", names);
  if (!payload.nodes.length) nodes.appendChild(memoryText("p", "noMatchingClaims"));
  if (!payload.edges.length) edges.appendChild(memoryText("p", "noMatchingRelationships"));
}

// Newest first under sticky date headers — the same idiom as the sessions
// slide-over, so the app has one list pattern rather than two that differ.
function appendGroupedClaims(root, claims, kind, names) {
  let previous = "";
  for (const claim of [...claims].sort((a, b) => claimSeenAt(b) - claimSeenAt(a))) {
    const group = window.DateGroups.group(claim.last_seen || claim.first_seen);
    if (group !== previous) {
      previous = group;
      root.appendChild(memoryText("h4", group, "claim-group"));
    }
    root.appendChild(renderClaim(claim, kind, names));
  }
}

function claimSeenAt(claim) {
  return Date.parse(claim.last_seen || claim.first_seen || "") || 0;
}

function drawGraph(payload) {
  window.Constellation?.render(payload, {
    activeType: $("graph-type").value,
    onClearType: () => {
      setTypeFilter("");
      void loadWorkspace();
    },
    onSelect: (node) => {
      // Scoped to the list: an expanded review queue holds a second copy of
      // the same proposed claim, and it sits earlier in the document.
      const item = document.querySelector(`#model-list [data-claim-kind="node"][data-claim-id="${CSS.escape(String(node.id))}"]`);
      if (!item) return;
      item.scrollIntoView({ behavior: "smooth", block: "center" });
      item.click();
    },
  });
}

function renderInsights(insights) {
  const root = $("pending-insights");
  root.replaceChildren();
  // List reflections that were offered at least once (shown/delivered/snoozed),
  // keeping unoffered queued reflections hidden so quiet hours and holds apply.
  const pending = insights.filter((item) =>
    ["delivered", "shown", "snoozed"].includes(item.state)
    && (item.delivered_at || item.state === "snoozed")
  // What was put off waits below what has not been answered, under its own small heading.
  ).sort((a, b) => (a.state === "snoozed") - (b.state === "snoozed"));
  for (const insight of pending) {
    if (insight.state === "snoozed" && !root.querySelector(".reflections-later")) {
      root.appendChild(textElement("h4", I18n.t("reflectionsLater"), "reflections-later"));
    }
    const item = document.createElement("article"); item.className = "model-item reflection-card";
    item.dataset.state = insight.state;
    const status = textElement("p", MemorySurface.formatReflectionStatus(insight), "meta reflection-status");
    item.append(status);
    const candidates = insight.claim_kind === "node" ? graphPayload.nodes : graphPayload.edges;
    const claim = candidates.find(c => c.id === insight.claim_id && c.statement === insight.statement_snapshot);
    const display = insight.rendered_text || (claim ? MemorySurface.statement(claim) : insight.statement_snapshot);
    const line = textElement("p", display, "reflection-text");
    item.append(line);
    if (!insight.rendered_text && claim) {
      line.dataset.memoryKey = insight.claim_kind + ":" + claim.id;
      const label = memoryText("small", "translatedLabel", "claim-translation");
      label.hidden = true;
      item.append(label);
    }
    const controls = MemorySurface.renderReflectionControls(insight, reflectionActionHandlers({
      claim,
      onDone: async () => { await loadWorkspace(); },
    }));
    item.appendChild(controls); root.appendChild(item);
  }
  if (!pending.length) root.appendChild(memoryText("p", "noReflections"));
  // Past two, the reflections not yet answered wait behind one button, as waiting messages do:
  // each card is a third of a phone screen, and the list grows.
  const rest = [...root.querySelectorAll('.reflection-card:not([data-state="snoozed"])')].slice(2);
  if (rest.length) {
    for (const card of rest) card.hidden = true;
    const more = textElement("button", I18n.plural("showMoreReflections", rest.length), "reflections-more");
    more.type = "button";
    more.addEventListener("click", () => {
      for (const card of rest) card.hidden = false;
      more.remove();
      rest[0].tabIndex = -1;
      rest[0].focus();
    });
    rest[0].before(more);
  }
}

// The stored kind is unchanged; only how it reads. Someone setting a limit about
// their brother should see a sentence, not the column it lands in.
function boundarySentence(kind, value) {
  if (kind === "never_store") return I18n.t("boundaryNeverStore", { value: value });
  if (kind === "never_initiate") return I18n.t("boundaryNeverInitiate", { value: value });
  return value;
}

function renderBoundaries(boundaries, mutedThemes = []) {
  const root = $("boundary-list"); root.replaceChildren();
  for (const boundary of boundaries) {
    const row = document.createElement("div"); row.className = "boundary-row";
    row.append(textElement("span", boundarySentence(boundary.kind, boundary.value)));
    row.append(actionButton(I18n.t("remove"), async () => {
      if (!await confirmSheet(I18n.t("removeBoundaryQuestion"), I18n.t("removeBoundaryDesc"), I18n.t("remove"))) return;
      Toast.show({
        message: I18n.t("changePending"), undoLabel: I18n.t("undo"), duration: 5000,
        onExpire: async () => {
          await api("/api/graph/boundaries", {
            method: "DELETE", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ kind: boundary.kind, value: boundary.value }),
          });
          await loadWorkspace();
        },
        onError: Toast.reportFailure,
      });
    }, "danger"));
    root.appendChild(row);
  }
  if (mutedThemes.length) {
    root.appendChild(textElement("h4", I18n.t("mutedThemesHeading"), "muted-themes-heading"));
    for (const theme of mutedThemes) {
      const row = document.createElement("div"); row.className = "boundary-row muted-theme-row";
      const quoteLabel = Array.isArray(theme.quotes) && theme.quotes.length
        ? theme.quotes.map((q) => `"${q}"`).join(" · ")
        : String(theme.statement || "");
      row.append(textElement("span", I18n.t("mutedThemeEntry", { quotes: quoteLabel })));
      row.append(actionButton(I18n.t("remove"), async () => {
        if (!await confirmSheet(I18n.t("removeBoundaryQuestion"), I18n.t("removeBoundaryDesc"), I18n.t("remove"))) return;
        Toast.show({
          message: I18n.t("changePending"), undoLabel: I18n.t("undo"), duration: 5000,
          onExpire: async () => {
            await api(
              `/api/graph/never-initiate/${encodeURIComponent(theme.claim_kind || "node")}/${encodeURIComponent(String(theme.claim_id))}`,
              { method: "DELETE" },
            );
            await loadWorkspace();
          },
          onError: Toast.reportFailure,
        });
      }, "danger"));
      root.appendChild(row);
    }
  }
  if (!boundaries.length && !mutedThemes.length) root.appendChild(textElement("p", I18n.t("noBoundaries")));
}

// Drafts belong to one stored copy of a document: a restore or re-upload gets a new token.
const researchEditDrafts = new Map();
const researchDraftKey = (path, token) => `${path}#${token || ""}`;

function renderResearchDrafts() {
  const root = $("research-documents");
  root.querySelector(".research-edit-drafts")?.remove();
  if (!researchEditDrafts.size) return;
  const actions = document.createElement("div");
  actions.className = "research-edit-drafts item-actions";
  for (const draft of researchEditDrafts.values()) {
    const label = draft.filename ? `${I18n.t("researchEditDraft")} · ${draft.filename}` : I18n.t("researchEditDraft");
    actions.appendChild(actionButton(label, () => openResearchEditor(draft)));
  }
  root.append(actions);
}

function renderResearchDetail(detail) {
  $("model-detail-title").textContent = detail.source_title;
  const body = $("model-detail-body"); body.replaceChildren();
  body.append(textElement("p", `${detail.source_ref} · ${detail.filename}`));
  for (const block of detail.blocks || []) {
    const article = document.createElement("article"); article.className = "model-item";
    article.append(textElement("strong", `${block.anchor}${block.needs_review ? ` · ${I18n.t("reviewRequired")}` : ""}`));
    article.append(textElement("p", block.text));
    const path = `/api/research/${detail.id}/blocks/${encodeURIComponent(block.anchor)}`;
    article.append(actionButton(I18n.t("correct"), () => {
      $("model-detail").close();
      const key = researchDraftKey(path, detail.edit_token);
      const draft = researchEditDrafts.get(key);
      if (draft && !draft.removed) {
        draft.latest = draft.latest || draft.previous !== block.text;
        draft.previous = block.text;
      }
      return openResearchEditor(draft || {
        id: detail.id, path, key, anchor: block.anchor, previous: block.text, text: block.text,
        edit_token: detail.edit_token, filename: detail.filename || detail.source_title || "",
      });
    }));
    body.appendChild(article);
  }
}

async function refreshResearchEditor(draft) {
  try {
    await loadResearchDocuments();
  } catch {
    // A failed list refresh does not undo a saved edit or discard the draft.
  }
  if (!draft) return;
  try {
    const detail = (await api(`/api/research/${draft.id}`)).document;
    const block = detail.edit_token === draft.edit_token
      ? detail.blocks?.find((entry) => entry.anchor === draft.anchor) : undefined;
    draft.removed = draft.removed || !block;
    if (block && !draft.removed) {
      draft.latest = draft.latest || draft.previous !== block.text;
      draft.previous = block.text;
    }
    if (!$("model-detail").open) renderResearchDetail(detail);
  } catch (error) {
    if (error.status === 404) draft.removed = true;
  }
}

function reportResearchEditFailure(error, draft) {
  const stale = error.status === 404 || error.status === 409;
  if (draft) {
    if (error.status === 404) draft.removed = true;
    researchEditDrafts.set(draft.key, draft);
    renderResearchDrafts();
  }
  Toast.show({
    message: I18n.t(stale ? (draft ? "researchEditChanged" : "researchUndoChanged")
      : error.status === 422 ? "researchEditBoundary" : "researchEditFailed"),
    ...(draft ? {
      undoLabel: I18n.t("researchEditDraft"), onUndo: () => openResearchEditor(draft),
    } : {}),
    onError: Toast.reportFailure,
    duration: 12000,
  });
  return stale;
}

async function openResearchEditor(draft) {
  const { previous, removed } = draft;
  const correction = await Sheet.text({
    title: I18n.t("correctExtracted"),
    subtitle: removed ? I18n.t("researchEditRemoved")
      : draft.latest ? `${I18n.t("researchEditLatest")} ${previous.slice(0, 140)}` : "",
    label: I18n.t("extractedText"),
    value: draft.text,
    maxLength: 10000,
    multiline: true,
    saveLabel: I18n.t(removed ? "close" : "save"),
    cancelLabel: I18n.t("cancel"),
    readOnly: Boolean(removed),
  }, { overCrisis: true });
  if (!correction || removed) return;
  const trimmed = correction.trim();
  if (trimmed === previous) {
    researchEditDrafts.delete(draft.key);
    renderResearchDrafts();
    return;
  }
  const patch = (text, expected_text) => api(draft.path, {
    method: "PATCH", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, expected_text, expected_document_token: draft.edit_token }),
  });
  try {
    await patch(trimmed, previous);
  } catch (error) {
    draft.text = trimmed;
    if (reportResearchEditFailure(error, draft)) await refreshResearchEditor(draft);
    return;
  }
  researchEditDrafts.delete(draft.key);
  renderResearchDrafts();
  Toast.show({
    message: I18n.t("sourceUpdated"), undoLabel: I18n.t("undo"), duration: 5000,
    onUndo: async () => {
      try {
        await patch(previous, trimmed);
      } catch (error) {
        if (reportResearchEditFailure(error)) await refreshResearchEditor();
        return;
      }
      await refreshResearchEditor();
    },
  });
  await refreshResearchEditor();
}

async function loadResearchDocuments(current = workspaceReadGuard()) {
  if (!current()) return;
  const payload = await api("/api/research");
  if (!current()) return;
  const root = $("research-documents"); root.replaceChildren();
  for (const source of payload.documents || []) {
    const item = document.createElement("article"); item.className = "model-item";
    item.append(textElement("strong", source.title || source.filename || source.ref));
    const format = source.format || "text";
    const formatLabel = { pdf: "PDF", html: "HTML", markdown: "Markdown" }[format] || I18n.t(`sourceFormat_${format}`);
    item.append(textElement("p", `${formatLabel} · ${I18n.t(`sourceStatus_${source.status || "indexed"}`)} · ${I18n.plural("reviews", source.review_count || 0)}`, "meta"));
    const actions = document.createElement("div"); actions.className = "item-actions";
    actions.append(actionButton(I18n.t("previewCorrect"), async () => {
      const detail = (await api(`/api/research/${source.id}`)).document;
      if (document.documentElement.classList.contains("therapy-covered")) return;
      renderResearchDetail(detail);
      $("model-detail").showModal();
    }));
    actions.append(actionButton(I18n.t("reindex"), async () => {
      await api(`/api/research/${source.id}/reindex`, { method: "POST" });
      await loadResearchDocuments();
    }));
    actions.append(actionButton(I18n.t("delete"), async () => {
      const deletePath = `/api/research/${source.id}` + (source.edit_token ? `?expected_document_token=${encodeURIComponent(source.edit_token)}` : "");
      if (!await confirmSheet(
        I18n.t("deleteSourceQuestion"),
        I18n.t("deleteSourceDesc"),
        I18n.t("delete"),
      )) return;
      Toast.show({
        message: I18n.t("changePending"), undoLabel: I18n.t("undo"), duration: 5000,
        onExpire: async () => {
          try {
            await api(deletePath, { method: "DELETE" });
          } catch (error) {
            if (error.status !== 409) throw error;
            await loadResearchDocuments();
            Toast.show({ message: I18n.t("researchSourceReplaced"), duration: 8000, onError: Toast.reportFailure });
            return;
          }
          await loadResearchDocuments();
        },
        onError: Toast.reportFailure,
      });
    }, "danger"));
    item.appendChild(actions);
    root.appendChild(item);
  }
  if (!root.children.length) root.appendChild(textElement("p", I18n.t("noResearch")));
  renderResearchDrafts();
}

function settingField(label, input) {
  const wrapper = document.createElement("label");
  if (input.type === "time") {
    wrapper.className = "time-field";
    const syncTime = () => { wrapper.dataset.time = input.value || "--:--"; };
    syncTime();
    input.addEventListener("input", syncTime);
    input.addEventListener("change", syncTime);
  }
  wrapper.append(textElement("span", label), input);
  return wrapper;
}

// The channel's key is what the server files it under; this is what a person
// reads. Every channel has a translated name, so a missing one would surface the
// key itself — the leak these labels exist to close.
function channelLabel(channel) {
  return I18n.t(`channel_${channel}`);
}

// What reached the person, as the server can prove it: a push service accepted it,
// the notification was tapped, or its card was on screen. The rest only waited in
// the app; it is counted below the list and never called sent.
const REACH_LABELS = { opened: "checkInOpened", sent: "checkInSent", seen: "checkInSeen" };
const REFLECTION_HISTORY_LABELS = {
  confirmed: "checkInReflectionConfirmed",
  delivered: "checkInReflectionOffered",
  shown: "checkInReflectionOffered",
  snoozed: "checkInReflectionSnoozed",
};

const LEGACY_CHECK_IN_BOILERPLATE = "A gentle check-in is here whenever it would be useful.";
const LEGACY_CHECK_IN_ABOUT_RE = /^A gentle check-in about .+ is here whenever useful\.$/;
const PAST_CHECK_IN_RECENT_LIMIT = 7;
const PAST_CHECK_IN_PAGE_SIZE = 14;
let pastCheckInState = { jobs: [], reflections: [], full: false, page: 1 };

function cleanCheckInSnippet(job) {
  const raw = typeof job.message === "string" ? job.message.trim() : "";
  if (!raw || raw === LEGACY_CHECK_IN_BOILERPLATE) return "";
  if (job.about && LEGACY_CHECK_IN_ABOUT_RE.test(raw)) return "";
  return raw;
}

function checkInContentPhrase(job) {
  const snippet = cleanCheckInSnippet(job);
  if (snippet) return snippet;
  const about = typeof job.about === "string" ? job.about.trim() : "";
  return about;
}

function reflectionHistoryPhrase(reflection) {
  const spoken = typeof reflection?.delivery_text === "string" ? reflection.delivery_text.trim() : "";
  if (spoken) return spoken;
  const rendered = typeof reflection?.rendered_text === "string" ? reflection.rendered_text.trim() : "";
  if (rendered) return rendered;
  return typeof reflection?.statement_snapshot === "string" ? reflection.statement_snapshot.trim() : "";
}

function reflectionLeadLabel(reflection) {
  const label = I18n.t("reflectionLabel");
  const persona = typeof reflection?.delivery_persona === "string" ? reflection.delivery_persona.trim().toLowerCase() : "";
  if (persona === "nico") return `Nico · ${label}`;
  if (persona === "luna") return `Luna · ${label}`;
  return label;
}

async function discussPastReflection(reflection) {
  if (typeof reflection?.delivery_session_id === "string" && reflection.delivery_session_id.trim()) {
    setWorkspaceVisible(false);
    document.dispatchEvent(new CustomEvent("therapy:session-open", {
      detail: {
        sessionId: reflection.delivery_session_id.trim(),
        focusTurnId: reflection.delivery_turn_id ?? null,
      },
    }));
    return;
  }
  const persona = window.Companion?.current?.() || "luna";
  const result = await api(`/api/insights/${encodeURIComponent(reflection.id)}/discuss`, {
    method: "POST",
    headers: { ...MemorySurface.accountHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify({ persona, language: I18n.locale() }),
  });
  setWorkspaceVisible(false);
  if (result?.session_id) {
    document.dispatchEvent(new CustomEvent("therapy:session-open", {
      detail: {
        sessionId: result.session_id,
        startVoice: true,
        autoPlayTurnId: result?.opening_turn?.has_audio ? result.opening_turn.id : null,
      },
    }));
  }
}

function renderPastCheckIns(jobs, options = {}) {
  const root = $("past-check-ins"); root.replaceChildren();
  if (Array.isArray(jobs)) pastCheckInState.jobs = jobs;
  if (Array.isArray(options.reflections)) {
    pastCheckInState.reflections = options.reflections;
  } else if (Array.isArray(jobs) && options.reflections === undefined) {
    pastCheckInState.reflections = Array.isArray(graphPayload?.pending_insights) ? graphPayload.pending_insights : [];
  }
  if (typeof options.full === "boolean") pastCheckInState.full = options.full;
  if (typeof options.page === "number") pastCheckInState.page = options.page;
  const allJobs = pastCheckInState.jobs;
  const allReflections = pastCheckInState.reflections;
  const reachedAt = (job) => (job.reach === "seen" ? (job.seen_at || job.opened_at || job.delivered_at) : job.delivered_at);
  const reflectionItems = allReflections
    .filter((item) => Object.hasOwn(REFLECTION_HISTORY_LABELS, item?.state) && item.delivered_at && reflectionHistoryPhrase(item))
    .map((item) => ({
      kind: "reflection",
      id: String(item.id),
      when: item.delivered_at,
      phrase: reflectionHistoryPhrase(item),
      lead: reflectionLeadLabel(item),
      statusKey: REFLECTION_HISTORY_LABELS[item.state],
      opened: item.state === "confirmed",
      promptKey: item.delivery_session_id ? "checkInOpenConversationPrompt" : "checkInDiscussPrompt",
      source: item,
    }));
  const reflectionIds = new Set(reflectionItems.map((item) => item.id));
  const jobItems = allJobs
    .filter((job) => (
      (Object.hasOwn(REACH_LABELS, job.reach) || (job.channel === "check_in" && job.message_id
        && (job.reach === "app_only" || job.disposition === "snoozed")))
      && (job.channel !== "check_in" || job.message_id !== null)
      && job.disposition !== "dismissed"
      && (checkInContentPhrase(job) || (job.channel === "check_in" && job.message_id))
      && !(job.insight_id && reflectionIds.has(String(job.insight_id)))
    ))
    .map((job) => ({
      kind: "check-in",
      id: String(job.id),
      when: reachedAt(job) || job.created_at,
      phrase: checkInContentPhrase(job) || I18n.t("checkInWaiting"),
      lead: channelLabel(job.channel),
      statusKey: REACH_LABELS[job.reach] || "waitedNotSent",
      opened: job.reach === "opened",
      source: job,
    }));
  const sent = [...jobItems, ...reflectionItems]
    .sort((a, b) => Date.parse(b.when) - Date.parse(a.when));
  if (!sent.length) {
    root.appendChild(textElement("p", I18n.t("noPastCheckIns")));
  } else {
    const total = sent.length;
    const totalPages = Math.max(1, Math.ceil(total / PAST_CHECK_IN_PAGE_SIZE));
    if (pastCheckInState.full) {
      pastCheckInState.page = Math.min(Math.max(1, pastCheckInState.page), totalPages);
    } else {
      pastCheckInState.page = 1;
    }
    const visible = pastCheckInState.full
      ? sent.slice(
        (pastCheckInState.page - 1) * PAST_CHECK_IN_PAGE_SIZE,
        pastCheckInState.page * PAST_CHECK_IN_PAGE_SIZE,
      )
      : sent.slice(0, PAST_CHECK_IN_RECENT_LIMIT);

    let previous = "";
    let group = null;
    for (const item of visible) {
      const key = window.DateGroups.group(item.when);
      if (key !== previous) {
        previous = key;
        group = document.createElement("section"); group.className = "check-in-group";
        group.appendChild(textElement("h4", I18n.t(key)));
        root.appendChild(group);
      }
      const entry = document.createElement("button");
      entry.type = "button";
      entry.className = "check-in-entry check-in-entry-action";
      entry.dataset.entryKind = item.kind;
      if (item.kind === "reflection") {
        entry.dataset.reflectionId = item.id;
      } else {
        entry.dataset.jobId = item.id;
      }
      entry.setAttribute("aria-label", `${item.phrase} — ${I18n.t(item.promptKey || "checkInDiscussPrompt")}`);
      const snippet = textElement("span", item.phrase, "check-in-snippet");
      const meta = document.createElement("span");
      meta.className = "check-in-meta";
      const timeText = window.DateGroups.formatEntryTime?.(item.when, I18n.locale()) || "";
      const metaParts = [item.lead];
      if (timeText) metaParts.push(timeText);
      const metaHead = textElement("span", metaParts.join(" · "), "check-in-meta-lead");
      const status = textElement("span", I18n.t(item.statusKey), "check-in-status");
      status.dataset.opened = String(item.opened);
      meta.append(metaHead, status);
      entry.append(snippet, meta);
      entry.addEventListener("click", async () => {
        if (entry.disabled) return;
        entry.disabled = true;
        try {
          if (item.kind === "reflection") {
            if (item.source.delivery_session_id) await discussPastReflection(item.source);
            else await previewCheckIn({ insight_id: item.id, rendered_text: item.phrase },
              item.lead, () => discussPastReflection(item.source));
          } else {
            const job = item.source;
            await previewCheckIn({
              id: job.channel === "check_in" ? job.message_id : null,
              job_id: job.id, channel: job.channel, disposition: job.disposition,
              about: job.about, context: cleanCheckInSnippet(job), message: item.phrase,
            }, item.lead);
          }
        } catch (error) {
          window.Toast?.reportFailure?.(error);
        } finally {
          entry.disabled = false;
        }
      });
      group.appendChild(entry);
    }

    if (total > PAST_CHECK_IN_RECENT_LIMIT) {
      const footer = document.createElement("div");
      footer.className = "check-in-history-controls";
      if (!pastCheckInState.full) {
        const seeAll = textElement(
          "button",
          I18n.t("checkInHistorySeeAll", { count: total }),
          "check-in-history-toggle",
        );
        seeAll.type = "button";
        seeAll.addEventListener("click", () => renderPastCheckIns(null, { full: true, page: 1 }));
        footer.appendChild(seeAll);
      } else {
        const back = textElement("button", I18n.t("checkInHistoryBackToRecent"), "check-in-history-toggle");
        back.type = "button";
        back.addEventListener("click", () => renderPastCheckIns(null, { full: false, page: 1 }));
        footer.appendChild(back);
        if (totalPages > 1) {
          const pager = document.createElement("div");
          pager.className = "check-in-history-pager";
          const prev = textElement("button", I18n.t("checkInHistoryPrev"), "check-in-page-btn");
          prev.type = "button";
          prev.dataset.dir = "prev";
          prev.disabled = pastCheckInState.page <= 1;
          prev.addEventListener("click", () => renderPastCheckIns(null, { full: true, page: pastCheckInState.page - 1 }));
          const indicator = textElement(
            "span",
            I18n.t("checkInHistoryPage", { page: pastCheckInState.page, total: totalPages }),
            "check-in-page-indicator",
          );
          const next = textElement("button", I18n.t("checkInHistoryNext"), "check-in-page-btn");
          next.type = "button";
          next.dataset.dir = "next";
          next.disabled = pastCheckInState.page >= totalPages;
          next.addEventListener("click", () => renderPastCheckIns(null, { full: true, page: pastCheckInState.page + 1 }));
          pager.append(prev, indicator, next);
          footer.appendChild(pager);
        }
      }
      root.appendChild(footer);
    }
  }
  const kept = allJobs.filter((job) => job.reach === "app_only").length;
  if (kept) root.appendChild(textElement("p", I18n.plural("checkInsKept", kept), "check-ins-kept"));
}

function upcomingDayLabel(weekdayKey) {
  const day = I18n.t(weekdayKey);
  return I18n.locale() === "en" ? day : day.toLocaleLowerCase(I18n.locale());
}

// The next scheduled contact, said in words with the two controls the section
// promises. Vague on purpose — the scheduler is probabilistic, so a precise time
// would be a lie. Skip retires just this one; Not this topic mutes the topic for
// good (and needs a topic to mute). Both refresh so the block reflects the new
// state at once.
function renderUpcoming(jobs, upcoming = null) {
  const root = $("upcoming-check-in"); root.replaceChildren();
  const pending = jobs
    .filter((job) => job.state === "pending")
    .sort((a, b) => Date.parse(a.due_at) - Date.parse(b.due_at))[0];
  const next = pending || (upcoming && upcoming.due_at && upcoming.channel ? upcoming : null);
  if (!next) {
    root.appendChild(textElement("p", I18n.t("noUpcomingCheckIn")));
    return;
  }
  const when = window.DateGroups.whenInWords(next.due_at);
  const phrase = when
    ? I18n.t("upcomingWhen", { day: upcomingDayLabel(when.weekday), part: I18n.t(when.daypart) })
    : I18n.t("upcomingSoon");
  const label = channelLabel(next.channel);
  const detail = next.about
    ? I18n.t("checkInAbout", { channel: label, topic: next.about })
    : label;
  const upcomingLine = document.createElement("p");
  upcomingLine.className = "upcoming-when";
  upcomingLine.append(`${phrase} — `);
  const labelAt = detail.indexOf(label);
  if (labelAt >= 0) {
    if (labelAt > 0) upcomingLine.append(detail.slice(0, labelAt));
    upcomingLine.append(textElement("span", label, "upcoming-channel"));
    if (labelAt + label.length < detail.length) upcomingLine.append(detail.slice(labelAt + label.length));
  } else {
    upcomingLine.append(detail);
  }
  root.appendChild(upcomingLine);

  if (!pending) return;

  const actions = document.createElement("div"); actions.className = "upcoming-actions";
  const skip = textElement("button", I18n.t("skipThisOne"));
  skip.type = "button"; skip.className = "upcoming-skip";
  const mute = textElement("button", I18n.t("notThisTopic"));
  mute.type = "button"; mute.className = "upcoming-mute"; mute.disabled = !pending.topic;
  // One press at a time, and a request that fails says so and gives the buttons back.
  const act = (button, send, done) => button.addEventListener("click", async () => {
    const account = window.TherapyAccountGate?.accountId;
    skip.disabled = mute.disabled = true;
    try {
      await send();
      if (account !== window.TherapyAccountGate?.accountId) return;
      done?.(account);
      await loadProactivity();
    } catch {
      if (account !== window.TherapyAccountGate?.accountId) return;
      Toast.show({ message: I18n.t("requestFailed"), duration: 6000, noticeKey: "request-failed" });
      skip.disabled = false;
      mute.disabled = !pending.topic;
    }
  });
  act(skip, () => api(`/api/proactivity/jobs/${encodeURIComponent(pending.id)}/suppress`, {
    method: "POST", headers: MemorySurface.accountHeaders(),
  }));
  // Muting a topic is a standing rule, not one skipped message: offer immediate Undo and list it in settings.
  const mutedTopic = pending.topic;
  act(mute, () => api("/api/proactivity/topics/suppress", {
    method: "POST", headers: { ...MemorySurface.accountHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify({ topic: mutedTopic }),
  }), (account) => {
    const headers = MemorySurface.accountHeaders();
    Toast.show({
      message: I18n.t("topicMuted", { topic: mutedTopic }),
      undoLabel: I18n.t("undo"),
      duration: 6000,
      onUndo: async () => {
        if (account !== window.TherapyAccountGate?.accountId) return;
        await api("/api/proactivity/topics/unsuppress", {
          method: "POST", headers: { ...headers, "Content-Type": "application/json" },
          body: JSON.stringify({ topic: mutedTopic }),
        });
        if (account !== window.TherapyAccountGate?.accountId) return;
        Toast.show({ message: I18n.t("topicUnmuted", { topic: mutedTopic }), duration: 5000 });
        await loadProactivity();
      },
      onError: Toast.reportFailure,
    });
  });
  actions.append(skip, mute);
  root.appendChild(actions);
}

const { confirmPushTest, renderPushState, syncPushIfGranted, knownPushState, PUSH_STATE_KEYS } = MemorySurface.bindPushSettings(api);
const { loadWaiting, loadSection, previewCheckIn, previewDuringCall } = MemorySurface.bindCheckIns(api, reflectionActionHandlers());

// Push lives at the top of check-ins; the menu row goes straight to it.
function openPushSettings() {
  setWorkspaceVisible(true);
  window.MemorySurface?.select("outreach", { focus: false, view: "notifications" });
  const title = workspace.querySelector(".workspace-header h2");
  // Turn on when it can be pressed; the screen's name when push is already on, blocked or still loading.
  const land = () => {
    title.scrollIntoView({ block: "start" });
    const button = $("push-subscribe");
    (button.disabled || !button.offsetParent ? title : button).focus({ preventScroll: true });
  };
  land();
  // The push state arrives with the page: the right control is found again once it has.
  void workspaceLoading.finally(() => {
    const focused = document.activeElement;
    if (workspace.hidden || workspace.dataset.view !== "notifications") return;
    // Only if the person has not moved on from where they were put.
    if (focused === document.body || focused === title || focused === $("push-subscribe")) land();
  });
}

// Cadence is one control with three states, not an on/off switch beside a
// frequency: a disabled channel has no rhythm, so "off" belongs on the same axis
// as weekly and daily rather than orthogonal to them. Reuses the app's chip idiom
// — one pressed sibling at a time — so it reads like every other filter row.
function cadenceControl(channel) {
  const root = document.createElement("div"); root.className = "filter-chips";
  const current = channel.enabled ? channel.frequency : "off";
  for (const value of ["off", "weekly", "daily"]) {
    const chip = document.createElement("button");
    chip.type = "button"; chip.className = "filter-chip"; chip.dataset.cadence = value;
    chip.textContent = value === "off" ? I18n.t("cadenceOff") : I18n.t(value);
    chip.setAttribute("aria-pressed", String(value === current));
    chip.addEventListener("click", () => {
      for (const sibling of root.children) sibling.setAttribute("aria-pressed", String(sibling === chip));
    });
    root.appendChild(chip);
  }
  return root;
}

// The chip choice, back into the two fields the server persists. Off keeps the
// stored frequency rather than inventing one, so turning a channel on again
// restores the rhythm it had.
function cadenceValue(root, channel) {
  const chosen = root.querySelector(".filter-chip[aria-pressed='true']")?.dataset.cadence || "off";
  return chosen === "off"
    ? { enabled: false, frequency: channel.frequency }
    : { enabled: true, frequency: chosen };
}

// Used only where Intl.supportedValuesOf is missing (Safari before 15.4).
const FALLBACK_TIMEZONES = [
  "UTC", "Africa/Cairo", "Africa/Johannesburg", "Africa/Lagos", "Africa/Nairobi",
  "America/Anchorage", "America/Argentina/Buenos_Aires", "America/Bogota", "America/Caracas",
  "America/Chicago", "America/Denver", "America/Halifax", "America/Lima", "America/Los_Angeles",
  "America/Mexico_City", "America/Montevideo", "America/New_York", "America/Phoenix",
  "America/Santiago", "America/Sao_Paulo", "America/St_Johns", "America/Toronto",
  "Asia/Bangkok", "Asia/Dhaka", "Asia/Dubai", "Asia/Hong_Kong", "Asia/Jakarta", "Asia/Jerusalem",
  "Asia/Karachi", "Asia/Kolkata", "Asia/Manila", "Asia/Seoul", "Asia/Shanghai", "Asia/Singapore",
  "Asia/Tehran", "Asia/Tokyo", "Atlantic/Azores", "Australia/Adelaide", "Australia/Brisbane",
  "Australia/Perth", "Australia/Sydney", "Europe/Amsterdam", "Europe/Athens", "Europe/Berlin",
  "Europe/Istanbul", "Europe/Lisbon", "Europe/London", "Europe/Madrid", "Europe/Moscow",
  "Europe/Paris", "Europe/Rome", "Pacific/Auckland", "Pacific/Honolulu",
];

function timezoneSelect(saved) {
  let zones = [];
  try { zones = Intl.supportedValuesOf("timeZone"); } catch { /* older engine: fallback list */ }
  const all = new Set(zones.length ? zones : FALLBACK_TIMEZONES);
  const detected = detectedTimezone();
  for (const zone of [saved, detected]) if (zone) all.add(zone);
  const select = document.createElement("select");
  for (const zone of [...all].sort()) select.appendChild(new Option(zone.replaceAll("_", " "), zone));
  select.value = saved || detected || "UTC";
  return select;
}

// Settings save as they change. One request per channel at a time: a change made
// while one is in flight waits and sends the latest values after it, so an older
// answer can never land over a newer edit.
const pendingSettingsFlushes = new Set();
let settingsSavesInFlight = 0;

function flushSettingsAutosave() {
  for (const flush of [...pendingSettingsFlushes]) flush();
}
window.addEventListener("pagehide", flushSettingsAutosave);
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") flushSettingsAutosave();
});

function settingsAutosave(save, status) {
  let inFlight = false, queued = false, timer = 0, fade = 0;
  // A save that failed offers itself again, beside the words that say so.
  const retry = textElement("button", I18n.t("retry"), "autosave-retry");
  retry.type = "button";
  retry.addEventListener("click", () => { void run(); });
  const show = (state, key) => {
    clearTimeout(fade);
    if (state === "error") status.after(retry);
    else retry.remove();
    status.dataset.state = state;
    status.textContent = I18n.t(key);
    if (state === "saved") fade = setTimeout(() => { status.dataset.state = ""; }, 1500);
  };
  const run = async () => {
    if (inFlight) { queued = true; return; }
    inFlight = true;
    settingsSavesInFlight += 1;
    try {
      await save();
      if (!queued) show("saved", "saved");
    } catch (error) {
      console.error("[settings save failed]", error);
      if (!queued) show("error", "saveFailed");
    } finally {
      settingsSavesInFlight -= 1;
      inFlight = false;
      if (queued) { queued = false; void run(); }
    }
  };
  const flush = () => {
    if (!timer) return;
    clearTimeout(timer); timer = 0;
    pendingSettingsFlushes.delete(flush);
    void run();
  };
  return {
    now() { clearTimeout(timer); timer = 0; pendingSettingsFlushes.delete(flush); void run(); },
    later() {
      clearTimeout(timer);
      timer = setTimeout(flush, 700);
      pendingSettingsFlushes.add(flush);
    },
    flush,
  };
}

function renderProactivity(channels) {
  flushSettingsAutosave();
  const root = $("proactivity-channels"); root.replaceChildren();
  for (const channel of channels) {
    const form = document.createElement("form"); form.className = "channel-settings";
    const head = document.createElement("div"); head.className = "channel-head";
    const status = document.createElement("span");
    status.className = "autosave-status"; status.setAttribute("role", "status"); status.dataset.state = "";
    const title = document.createElement("div"); title.className = "channel-title";
    const state = textElement("span", "", "state-pill channel-state");
    title.append(textElement("h4", channelLabel(channel.channel)), state);
    head.append(title, status);
    form.appendChild(head);
    // What the channel sends, for the three a person schedules here.
    const about = { check_in: "channelAbout_check_in", greeting: "channelAbout_greeting", digest: "channelAbout_digest" }[channel.channel];
    if (about) form.appendChild(textElement("p", I18n.t(about), "channel-about"));
    const cadence = cadenceControl(channel);
    const timezone = timezoneSelect(channel.timezone);
    const quietStart = document.createElement("input"); quietStart.type = "time"; quietStart.value = channel.quiet_start;
    const quietEnd = document.createElement("input"); quietEnd.type = "time"; quietEnd.value = channel.quiet_end;
    const schedule = document.createElement("input"); schedule.type = "time"; schedule.value = channel.schedule_time;
    const day = document.createElement("select");
    ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
      .forEach((key, index) => day.appendChild(new Option(I18n.t(key), String(index))));
    day.value = String(channel.schedule_day);
    const dayField = settingField(I18n.t("day"), day);
    dayField.className = "day-field";
    dayField.dataset.daily = I18n.t("everyDay");
    const topic = document.createElement("input"); topic.maxLength = 500; topic.value = channel.topic || ""; topic.placeholder = I18n.t(channel.channel === "check_in" ? "optionalTopic" : "optionalTopicAny");
    // A label around three buttons hands any click on its caption to Off.
    const cadenceField = document.createElement("fieldset"); cadenceField.className = "cadence-field";
    cadenceField.append(textElement("legend", I18n.t("cadence")), cadence);
    // An Off channel folds its schedule away, so on and off never look alike.
    const markCadence = () => {
      const chosen = cadence.querySelector(".filter-chip[aria-pressed='true']");
      form.dataset.cadence = chosen?.dataset.cadence || "off";
      state.textContent = chosen?.textContent || I18n.t("cadenceOff");
      // A daily check-in has no day to pick.
      day.disabled = form.dataset.cadence === "daily";
    };
    markCadence();
    form.append(
      cadenceField, textElement("p", I18n.t("channelOffHint"), "channel-off-hint"),
      settingField(I18n.t("timezone"), timezone),
      settingField(I18n.t("quietFrom"), quietStart), settingField(I18n.t("quietUntil"), quietEnd),
      settingField(I18n.t("deliveryTime"), schedule), dayField,
      settingField(I18n.t("topic"), topic),
    );
    const autosave = settingsAutosave(async () => {
      const current = workspaceReadGuard();
      const { enabled, frequency } = cadenceValue(cadence, channel);
      await api(`/api/proactivity/${channel.channel}`, {
        method: "PUT", headers: { "Content-Type": "application/json" }, keepalive: true,
        body: JSON.stringify({
          enabled, timezone: timezone.value,
          quiet_start: quietStart.value, quiet_end: quietEnd.value,
          schedule_time: schedule.value, schedule_day: Number(day.value),
          frequency, topic: topic.value || null,
        }),
      });
      if (!current()) return;
      channel.frequency = frequency;
      api("/api/proactivity/jobs").then((ledger) => {
        if (!current()) return;
        renderUpcoming(ledger.jobs || [], ledger.upcoming);
        renderPastCheckIns(ledger.jobs || [], { reflections: ledger.reflections });
      }).catch((error) => console.warn("[check-in ledger refresh failed]", error));
    }, status);
    cadence.addEventListener("click", (event) => {
      if (!event.target.closest(".filter-chip")) return;
      markCadence();
      autosave.now();
    });
    for (const control of [timezone, quietStart, quietEnd, schedule, day]) {
      control.addEventListener("change", () => autosave.now());
    }
    topic.addEventListener("input", () => autosave.later());
    topic.addEventListener("blur", () => autosave.flush());
    topic.addEventListener("keydown", (event) => {
      if (event.key !== "Enter") return;
      event.preventDefault();
      autosave.flush();
    });
    form.addEventListener("submit", (event) => event.preventDefault());
    root.appendChild(form);
  }
}

// "2026-12-21" is a calendar day, not midnight UTC: read as local it stays the same day everywhere.
function digestPeriod(digest) {
  const day = (iso) => new Date(...iso.split("-").map((part, index) => Number(part) - (index === 1 ? 1 : 0)));
  const [start, end] = [day(digest.period_start), day(digest.period_end)];
  if (Number.isNaN(start.getTime()) || Number.isNaN(end.getTime())) {
    return `${digest.period_start} – ${digest.period_end}`;
  }
  return new Intl.DateTimeFormat(I18n.locale(), { dateStyle: "medium" }).formatRange(start, end);
}

// The server writes the digest as plain lines: a heading, then "• " bullets. Shown as headings and
// lists, so a wrapped line hangs under its own words.
function digestBody(text) {
  const body = document.createElement("div"); body.className = "digest-body";
  const headings = new Set([I18n.t("digestHeading"), I18n.t("digestReading")]);
  let list = null;
  for (const line of text.split("\n").map((part) => part.trim()).filter(Boolean)) {
    if (line.startsWith("•")) {
      if (!list) { list = document.createElement("ul"); body.append(list); }
      list.append(textElement("li", line.slice(1).trim()));
      continue;
    }
    list = null;
    body.append(textElement(headings.has(line) ? "h4" : "p", line));
  }
  return body;
}

function reportOpened(jobId) {
  void api(`/api/proactivity/jobs/${encodeURIComponent(jobId)}/opened`, {
    method: "POST", headers: MemorySurface.accountHeaders(),
  }).catch(() => {});
}

function renderMutedTopics(topics) {
  const section = $("muted-topics-section");
  const root = $("muted-topics");
  if (!section || !root) return;
  const list = Array.isArray(topics) ? topics : [];
  root.replaceChildren();
  section.hidden = list.length === 0;
  list.forEach((topic, index) => {
    const row = document.createElement("div");
    row.className = "muted-topic-row";
    row.setAttribute("role", "listitem");
    const label = textElement("span", topic, "muted-topic-name");
    label.id = `muted-topic-${index}`;
    const allow = textElement("button", I18n.t("allowTopicAgain"), "muted-topic-allow");
    allow.type = "button";
    allow.dataset.i18n = "allowTopicAgain";
    allow.setAttribute("aria-describedby", label.id);
    allow.addEventListener("click", async () => {
      const account = window.TherapyAccountGate?.accountId;
      allow.disabled = true;
      try {
        await api("/api/proactivity/topics/unsuppress", {
          method: "POST",
          headers: { ...MemorySurface.accountHeaders(), "Content-Type": "application/json" },
          body: JSON.stringify({ topic }),
        });
        if (account !== window.TherapyAccountGate?.accountId) return;
        Toast.show({ message: I18n.t("topicUnmuted", { topic: topic }), duration: 5000 });
        await loadProactivity();
      } catch (error) {
        if (account !== window.TherapyAccountGate?.accountId) return;
        Toast.reportFailure(error);
        allow.disabled = false;
      }
    });
    row.append(label, allow);
    root.appendChild(row);
  });
}

let latestProactivityLoad = 0;

async function loadProactivity(current = workspaceReadGuard()) {
  const load = ++latestProactivityLoad;
  const fresh = () => load === latestProactivityLoad && current();
  if (!fresh()) return false;
  const results = await Promise.allSettled([
    loadSection(["proactivity-channels"], "/api/proactivity",
      settings => renderProactivity(settings.channels || []), fresh),
    loadSection(["muted-topics"], "/api/proactivity/topics/suppressed",
      payload => renderMutedTopics(payload.topics || []), fresh),
    loadWaiting(pendingCheckInJobId, fresh, jobId => {
      if (!fresh() || pendingCheckInJobId !== jobId) return;
      pendingCheckInJobId = null;
      reportOpened(jobId);
    }),
    loadSection(["digest-list"], "/api/proactivity/digests", renderDigests, fresh),
    loadSection(["upcoming-check-in", "past-check-ins"], "/api/proactivity/jobs", ledger => {
      renderUpcoming(ledger.jobs || [], ledger.upcoming);
      renderPastCheckIns(ledger.jobs || [], { reflections: ledger.reflections, full: false, page: 1 });
      reportVisibleModel();
    }, fresh),
    renderPushState({ isCurrent: fresh }),
  ]);
  return results.every(result => result.status === "fulfilled" && result.value !== false);
}

function renderDigests(digests) {
  const digestRoot = $("digest-list"); digestRoot.replaceChildren();
  for (const digest of digests.digests || []) {
    const article = document.createElement("article"); article.className = "model-item";
    article.append(textElement("strong", digestPeriod(digest)));
    article.appendChild(digestBody(MemorySurface.digestText(digest.content)));
    digestRoot.appendChild(article);
  }
}

for (const input of [$("research-file"), $("data-restore-file")]) {
  input.addEventListener("change", () => {
    input.closest("label").dataset.file = input.files?.[0]?.name || "";
  });
}
$("research-file").addEventListener("change", (event) => {
  $("research-upload").querySelector("button[type='submit']").disabled = !event.target.files?.length;
});

// How much it knows, and the one number that asks for action. A returning
// user needs scale and urgency, not a repeated explanation of the feature.
function renderMemoryStat(payload, rebuildQueue = true) {
  const claims = (payload.nodes || []).length + (payload.edges || []).length;
  const toReview = proposedClaims(payload).length;
  const parts = [MemorySurface.counts(payload, $("graph-type").value || $("graph-status").value)];
  if (toReview) parts.push(I18n.plural("toReview", toReview));
  setText("model-subtitle", parts.join(" · "));
  // Nothing learned yet, and no filter to blame: say so once instead of
  // offering filters over an empty list.
  const empty = claims === 0 && !$("graph-type").value && !$("graph-status").value;
  $("memory-panel-memories").dataset.empty = String(empty);
  const hint = $("graph-hint");
  hint.dataset.i18n = empty ? "memoryEmpty" : "tapStarToFilter";
  hint.textContent = I18n.t(hint.dataset.i18n);

  // The review queue is the highest-value action on this page and used to sit
  // below the fold behind two rows of filters.
  const queue = $("review-queue");
  $("review-queue-wrap").hidden = toReview === 0;
  if (!toReview) {
    collapseReviewQueue();
    return;
  }
  queue.textContent = I18n.plural("reviewQueue", toReview);
  queue.setAttribute("aria-label", I18n.plural("reviewQueue", toReview));
  // Confirming reloads the workspace; re-render in place so the panel does not
  // snap shut underneath the person still working through it.
  if (rebuildQueue && queue.getAttribute("aria-expanded") === "true") renderReviewQueue(payload);
}

function proposedClaims(payload) {
  return [
    ...(payload.nodes || []).map((claim) => [claim, "node"]),
    ...(payload.edges || []).map((claim) => [claim, "edge"]),
  ].filter(([claim]) => claim.status === "proposed" || claim.status === "needs_revalidation");
}

// Confirm/Reject inline: `renderClaim` already grows those two buttons for a
// proposed claim, so the queue is the same row, not a second implementation.
function renderReviewQueue(payload) {
  const list = $("review-queue-list");
  const names = new Map((payload.nodes || []).map((node) => [node.id, MemorySurface.statement(node)]));
  list.replaceChildren();
  for (const [claim, kind] of proposedClaims(payload)) {
    list.appendChild(renderClaim(claim, kind, names));
  }
}

function collapseReviewQueue() {
  $("review-queue").setAttribute("aria-expanded", "false");
  const list = $("review-queue-list");
  list.hidden = true;
  list.replaceChildren();
}

function setText(id, text) {
  const element = $(id);
  if (element) element.textContent = text;
}

// The type filter *is* the constellation: tapping a star filters the list, so
// a whole chip row disappears and the graph earns the space it occupies.
function setTypeFilter(type) {
  $("graph-type").value = NODE_TYPES.includes(type) || EDGE_TYPES.includes(type)
    ? type
    : "";
  const active = $("graph-type-active");
  active.replaceChildren();
  active.hidden = !$("graph-type").value;
  if ($("graph-type").value) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "filter-chip active-type";
    chip.append(memoryText("span", memoryTypeKey($("graph-type").value)));
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    icon.classList.add("icon");
    icon.setAttribute("aria-hidden", "true");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", "#i-x");
    icon.appendChild(use);
    chip.appendChild(icon);
    chip.dataset.i18nAria = "clearTypeFilter";
    chip.setAttribute("aria-label", I18n.t("clearTypeFilter"));
    chip.addEventListener("click", () => {
      setTypeFilter("");
      void loadWorkspace();
    });
    active.appendChild(chip);
  }
  return $("graph-type").value;
}

// Scale, said plainly, each a way in to where it lives — the page a worried
// person opens needs a sense of how much is kept, not a number that goes nowhere.
function renderStoredCounts(payload, conversationCount) {
  const root = $("stored-counts");
  if (!root) return;
  root.replaceChildren();
  root.dataset.conversationCount = String(conversationCount);
  root.appendChild(storedCount(
    MemorySurface.counts(payload, $("graph-type").value || $("graph-status").value),
    () => window.MemorySurface?.select("memories"),
  ));
  root.appendChild(storedCount(
    I18n.plural("conversationsStored", conversationCount), openConversationList,
  ));
}

function storedCount(label, go) {
  const button = textElement("button", label, "stored-count");
  button.type = "button";
  button.addEventListener("click", go);
  return button;
}

function openConversationList() {
  setWorkspaceVisible(false);
  void window.Sessions?.open();
}

// Three gestures start a workspace load and none of them awaits it: opening the
// workspace, tapping a type star on the constellation, and tapping a filter
// chip. They overlap freely, so the two things below exist to keep that honest.
//
// `workspaceLoadsInFlight` is why `aria-busy` is not simply removed at the end
// of a load. It is one attribute shared by every load, so the first one to
// finish used to clear it on behalf of all of them — the lists announced they
// were ready while a rebuild was still coming, and that rebuild then threw away
// whatever the owner had opened in the meantime. Counting means the all-clear
// waits for the last load rather than the first.
//
// `latestWorkspaceLoad` is why a superseded load returns without rendering.
// Responses do not arrive in the order they were asked for, so an older payload
// could otherwise land last and win — leaving the list showing a filter the
// chips say is no longer applied. Only the newest load may touch the page or
// `graphPayload`; the older ones still finish, and still count, but stay quiet.
let workspaceLoadsInFlight = 0;
let latestWorkspaceLoad = 0;
let workspaceLoaded = false;
let pendingCheckInJobId = null;
let pendingModelJobId = null;

function reportVisibleModel() {
  if (!pendingModelJobId || !canReadWorkspace() || workspace.hidden || $("memory-panel-memories").hidden
      || document.visibilityState !== "visible" || !pastCheckInState.jobs.some(job => job.id === pendingModelJobId)) return;
  reportOpened(pendingModelJobId);
  pendingModelJobId = null;
}
document.addEventListener("therapy:memory-tab", reportVisibleModel);
document.addEventListener("therapy:uncovered", reportVisibleModel);
document.addEventListener("visibilitychange", reportVisibleModel);

function canReadWorkspace() {
  return !document.documentElement.classList.contains("therapy-covered")
    && (!window.TherapyAccountGate
      || window.TherapyAccountGate.accountId !== undefined
      || window.TherapyAccountGate.settled === true);
}

function workspaceReadGuard() {
  const load = latestWorkspaceLoad;
  const accountId = window.TherapyAccountGate?.accountId;
  return () => load === latestWorkspaceLoad && accountId === window.TherapyAccountGate?.accountId
    && canReadWorkspace();
}

let lastAccountId = window.TherapyAccountGate?.accountId;
document.addEventListener("therapy:account-changed", () => {
  pendingClaimMutations.clear();
  const previousAccountId = lastAccountId;
  lastAccountId = window.TherapyAccountGate?.accountId;
  ++latestWorkspaceLoad;
  workspaceLoaded = false;
  pendingCheckInJobId = null;
  workspaceTries.stop();
  graphPayload = { nodes: [], edges: [], boundaries: [], pending_insights: [] };
  pastCheckInState = { jobs: [], reflections: [], full: false, page: 1 };
  for (const id of ["model-nodes", "model-edges", "pending-insights", "stored-counts", "model-graph",
                    "model-subtitle", "boundary-list", "past-check-ins", "research-documents",
                    "proactivity-channels", "muted-topics", "upcoming-check-in", "in-app-outreach", "digest-list"]) $(id).replaceChildren();
  $("muted-topics-section").hidden = true;
  $("muted-topics").removeAttribute("data-load-failed");
  delete $("stored-counts").dataset.conversationCount;
  collapseReviewQueue();
  $("review-queue-wrap").hidden = true;
  if (lastAccountId !== undefined && lastAccountId !== previousAccountId) resumeRoutes();
});

const workspaceTries = Reconnect.patience();

async function loadWorkspace(opening = false, previous = null, onGraph = null) {
  workspaceLoaded = false;
  if (!canReadWorkspace()) return;
  lastAccountId = window.TherapyAccountGate?.accountId;
  const params = new URLSearchParams();
  const type = $("graph-type").value;
  if (NODE_TYPES.includes(type)) params.set("node_type", type);
  if (EDGE_TYPES.includes(type)) params.set("edge_type", type);
  if ($("graph-status").value) params.set("status", $("graph-status").value);
  // Said out loud, because reloading here does not update the lists — it
  // throws them away and builds them again, taking whatever the owner had
  // open in them along. A screen reader that reads a list while it is being
  // replaced reads half of two of them, and until now this was the one list
  // in the app with no way to know it was mid-rebuild. Same attribute as the
  // transcript and the conversations list, so there is one answer to "is this
  // ready" rather than three.
  const rebuilding = [$("model-nodes"), $("model-edges")];
  if (!previous) ++latestWorkspaceLoad;
  const current = workspaceReadGuard();
  if (!previous) MemorySurface.invalidateTranslations();
  workspaceLoadsInFlight += 1;
  for (const list of rebuilding) list.setAttribute("aria-busy", "true");
  let results;
  try {
    const readGraph = onGraph ? timedClaimRequest : api;
    const finishGraph = () => {
      const done = onGraph;
      onGraph = null;
      done?.();
    };
    const graph = () => readGraph(`/api/graph?${params}`, { headers: MemorySurface.accountHeaders() }).then(payload => {
      if (!current()) return;
      if (!Array.isArray(payload?.nodes) || !Array.isArray(payload?.edges)) throw new Error("Invalid graph response");
      graphPayload = payload;
      MemorySurface.setClaims(payload, api, drawGraph, claimRelationship, opening === true);
      finishGraph();
      renderMemoryStat(graphPayload);
      renderGraphList(graphPayload); drawGraph(graphPayload);
      renderInsights(graphPayload.pending_insights || []);
      renderBoundaries(graphPayload.boundaries || [], graphPayload.muted_themes || []);
    }).finally(finishGraph);
    const reads = [graph, () => loadResearchDocuments(current), () => loadProactivity(current), () => api("/api/sessions")];
    results = await Promise.allSettled(reads.map((read, index) =>
      previous?.[index].status === "fulfilled" ? previous[index].value : read()));
    if (!current()) return;
    for (const result of results) if (result.status === "rejected") throw result.reason;
    const [, , outreach, sessions] = results;
    renderStoredCounts(graphPayload, (sessions.value.sessions || []).length);
    workspaceLoaded = outreach.value;
    if (workspaceTries.stop()) setStatus("");
  } catch (error) {
    if (!current() || workspace.hidden) return;
    console.error("[memory page read failed]", error);
    const told = !Reconnect.mayPass(error) || workspaceTries.failed(() => {
      if (current() && !workspace.hidden) void loadWorkspace(opening, results);
    });
    if (told) setStatus(`error: ${error.message}`);
  } finally {
    // Even when the load failed. A list left permanently busy is a list
    // nothing will ever read again, which is a worse outage than a stale one.
    workspaceLoadsInFlight -= 1;
    if (workspaceLoadsInFlight === 0) {
      for (const list of rebuilding) list.removeAttribute("aria-busy");
    }
  }
}

$("review-queue").addEventListener("click", () => {
  const queue = $("review-queue");
  if (queue.getAttribute("aria-expanded") === "true") {
    collapseReviewQueue();
    return;
  }
  queue.setAttribute("aria-expanded", "true");
  $("review-queue-list").hidden = false;
  renderReviewQueue(graphPayload);
});

$("model-graph").addEventListener("click", (event) => {
  // Clusters only. The drilled-in orbit also carries `data-type`, and matching
  // it would re-filter (and reload) on every tap of an individual claim star.
  // An already-active cluster is handled by Constellation (drilling into its
  // claims); reloading here would overwrite the drilled-in view with `/api/graph`.
  const cluster = event.target.closest?.(".graph-cluster");
  if (!cluster || cluster.classList.contains("active")) return;
  setTypeFilter(cluster.dataset.type);
  void loadWorkspace();
});

// The claim list's sticky date headers have to park below the sticky
// constellation, and its height moves with font scaling and translation —
// so it is measured rather than guessed at in a magic number.
(() => {
  const card = document.querySelector(".constellation-card");
  const panel = $("memory-panel-memories");
  if (!card || !panel) return;
  const sync = () => {
    const padTop = parseFloat(getComputedStyle(card).paddingTop) || 0;
    const height = Math.round(card.getBoundingClientRect().height - padTop);
    if (height > 0) panel.style.setProperty("--constellation-h", `${height}px`);
  };
  if (typeof ResizeObserver === "function") {
    const observer = new ResizeObserver(sync);
    try {
      observer.observe(card, { box: "border-box" });
    } catch {
      observer.observe(card);
    }
  }
  sync();
})();

// Shown until acknowledged: the shared brain is a one-time explanation, not
// permanent chrome.
(() => {
  const note = $("memory-note");
  const sync = () => {
    try { note.hidden = window.AccountPrefs.get("memoryNoteSeen") === "1"; } catch { note.hidden = false; }
  };
  sync();
  document.addEventListener("therapy:account-changed", sync);
  $("memory-note-dismiss").addEventListener("click", () => {
    note.hidden = true;
    try { window.AccountPrefs.set("memoryNoteSeen", "1"); } catch { /* no-op */ }
  });
})();

for (const type of [...NODE_TYPES, ...EDGE_TYPES]) {
  const option = memoryText("option", memoryTypeKey(type));
  option.value = type;
  $("graph-type").appendChild(option);
}
// The same filter as tapping a star, for anyone the map is only a picture to.
$("graph-type").addEventListener("change", () => {
  setTypeFilter($("graph-type").value);
  void loadWorkspace();
});
// The status select is sr-only — the visible control is the chip row below — so
// its options only need a valid value to hold; the label reads in words too.
for (const status of CLAIM_STATUSES) {
  const option = memoryText("option", CLAIM_STATUS_LABELS[status]);
  option.value = status;
  $("graph-status").appendChild(option);
}
function buildFilterChips(rootId, values, selectId, allKey, keys) {
  const root = $(rootId);
  for (const value of ["", ...values]) {
    const chip = memoryText("button", value ? keys[value] : allKey, "filter-chip");
    chip.type = "button";
    chip.dataset.value = value;
    chip.setAttribute("aria-pressed", String(value === ""));
    chip.addEventListener("click", () => {
      const select = $(selectId);
      select.value = value;
      for (const sibling of root.children) {
        sibling.setAttribute("aria-pressed", String(sibling === chip));
      }
      void loadWorkspace();
    });
    root.appendChild(chip);
  }
}
// Only status keeps a chip row; type moved onto the constellation.
buildFilterChips("graph-status-chips", CLAIM_STATUSES, "graph-status", "anyStatus", CLAIM_STATUS_LABELS);
document.addEventListener("therapy:ui-language", () => {
  if (!$("model-subtitle").textContent) return;
  drawGraph(graphPayload);
  renderMemoryStat(graphPayload, false);
  const count = $("stored-counts").dataset.conversationCount;
  if (count !== undefined) renderStoredCounts(graphPayload, Number(count));
});
$("graph-filters").addEventListener("submit", (event) => {
  event.preventDefault(); void loadWorkspace();
});
$("boundary-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const boundary = { kind: $("boundary-kind").value, value: $("boundary-value").value.trim() };
  if (!boundary.value) return;
  let destructiveTotal = 0;
  let hasCleanup = false;
  let requestBody = { ...boundary };
  let savedResponse = null;
  try {
    if (boundary.kind === "never_store") {
      let preview = (await api("/api/graph/boundaries/preview", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(boundary),
      })).preview || { total: 0, sample_statements: [] };
      for (let attempt = 0; attempt < 2; attempt += 1) {
        destructiveTotal = Number(preview.total || 0);
        const cleanup = preview.cleanup;
        hasCleanup = cleanup && Object.values(cleanup).some(count => count > 0);
        const docCount = Number(preview.research_documents || 0);
        const unverifiedCount = Number(preview.unverified_research_documents || 0);
        requestBody = {
          ...boundary,
          expected_total: destructiveTotal,
          ...(cleanup ? { expected_cleanup: cleanup } : {}),
          expected_research_documents: docCount,
          expected_unverified_research_documents: unverifiedCount,
          ...(typeof preview.approval_token === "string" && preview.approval_token
            ? { expected_approval_token: preview.approval_token }
            : {}),
        };
        if (destructiveTotal > 0 || unverifiedCount > 0 || hasCleanup) {
          const sampleItems = (preview.sample_statements || []).slice(0, 3);
          const samplesText = sampleItems.length ? `\n\n${sampleItems.map((s) => `• ${s}`).join("\n")}` : "";
          const derivedCount = Math.max(0, destructiveTotal - docCount);
          let titleText;
          let descText;
          if (destructiveTotal === 0) {
            titleText = I18n.t("neverStoreUnverifiedTitle");
            descText = "";
          } else if (docCount > 0 && derivedCount === 0) {
            titleText = I18n.t(
              docCount === 1 ? "neverStorePreviewDocsTitle_one" : "neverStorePreviewDocsTitle",
              { count: docCount, value: boundary.value },
            );
            descText = I18n.t(
              docCount === 1 ? "neverStorePreviewDocsDesc_one" : "neverStorePreviewDocsDesc",
              { count: docCount, value: boundary.value, samples: samplesText },
            );
          } else if (docCount > 0 && derivedCount > 0) {
            const derivedLabel = I18n.t(
              derivedCount === 1 ? "neverStoreDerivedCount_one" : "neverStoreDerivedCount_other",
              { count: derivedCount },
            );
            const derivedKind = I18n.t(
              derivedCount === 1 ? "neverStoreDerivedKind_one" : "neverStoreDerivedKind_other",
            );
            const docsLabel = I18n.t(
              docCount === 1 ? "neverStoreDocCount_one" : "neverStoreDocCount_other",
              { count: docCount },
            );
            const origKind = I18n.t(
              docCount === 1 ? "neverStoreOrigKind_one" : "neverStoreOrigKind_other",
            );
            titleText = I18n.t("neverStorePreviewMixedTitle", {
              derived: derivedLabel, docs: docsLabel, value: boundary.value,
            });
            descText = I18n.t("neverStorePreviewMixedDesc", {
              derived: derivedLabel,
              derivedKind: derivedKind,
              docs: docsLabel,
              origKind: origKind,
              value: boundary.value,
              samples: samplesText,
            });
          } else {
            titleText = I18n.t(
              derivedCount === 1 ? "neverStorePreviewTitle_one" : "neverStorePreviewTitle",
              { count: derivedCount, value: boundary.value },
            );
            descText = I18n.t(
              derivedCount === 1 ? "neverStorePreviewDesc_one" : "neverStorePreviewDesc",
              { count: derivedCount, value: boundary.value, samples: samplesText },
            );
          }
          if (hasCleanup) {
            if (!destructiveTotal) titleText = I18n.t("cleanupTitle", { value: boundary.value });
            const extra = [I18n.t("cleanupDetails", cleanup)];
            if (cleanup.schedules) extra.push(I18n.t("cleanupSchedules", cleanup));
            descText = [descText, ...extra].filter(Boolean).join("\n\n");
          }
          if (Number(preview.html_documents || 0) > 0) {
            descText = `${descText}\n\n${I18n.t("neverStoreHtmlNote")}`;
          }
          if (unverifiedCount > 0) {
            const filenames = (preview.unverified_research_filenames || []).map((name) => `• ${name}`).join("\n");
            const notice = I18n.t("neverStoreUnverifiedDesc", { filenames: filenames });
            descText = descText ? `${descText}\n\n${notice}` : notice;
          }
          if (attempt > 0) {
            descText = `${I18n.t("neverStorePreviewChanged")}\n\n${descText}`;
          }
          const confirmed = await confirmSheet(
            titleText,
            descText,
            I18n.t(destructiveTotal > 0 || hasCleanup ? "neverStoreConfirmButton" : "neverStoreUnverifiedButton"),
          );
          if (!confirmed) return;
        }
        try {
          savedResponse = await api("/api/graph/boundaries", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify(requestBody),
          });
          break;
        } catch (err) {
          if (err?.status === 409 && err?.detail?.preview && attempt === 0) {
            preview = err.detail.preview;
            continue;
          }
          throw err;
        }
      }
    } else {
      savedResponse = await api("/api/graph/boundaries", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(requestBody),
      });
    }
    $("boundary-value").value = ""; await loadWorkspace();
    const created = savedResponse?.created !== false;
    if (!created || hasCleanup || (boundary.kind === "never_store" && destructiveTotal > 0)) {
      Toast.show({
        message: boundary.kind === "never_store" && destructiveTotal > 0
          ? I18n.t("neverStoreAdded")
          : I18n.t("boundaryAdded"),
        duration: 4000,
      });
      return;
    }
    Toast.show({
      message: I18n.t("boundaryAdded"), undoLabel: I18n.t("undo"), duration: 5000,
      onUndo: async () => {
        await api("/api/graph/boundaries", {
          method: "DELETE", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(boundary),
        });
        await loadWorkspace();
      },
      onError: Toast.reportFailure,
    });
  } catch (err) {
    Toast.show({
      message: (typeof err?.message === "string" && err.message) ? err.message : I18n.t("requestFailed"),
      duration: 6000,
      noticeKey: "boundary-error",
    });
  }
});
$("research-upload").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("research-file").files[0]; if (!file) return;
  const body = new FormData(); body.append("file", file);
  await api("/api/research/ingest", { method: "POST", body });
  $("research-file").value = ""; $("research-file").closest("label").dataset.file = "";
  event.target.querySelector("button[type='submit']").disabled = true;
  await loadResearchDocuments();
});
$("data-export").addEventListener("click", () => { location.href = "/api/data/export"; });
function syncRestoreButton() {
  $("data-restore").disabled = !$("data-restore-file").files?.length;
}
$("data-restore-file").addEventListener("change", syncRestoreButton);
syncRestoreButton();
function reportDestructiveError(anchorId, error) {
  const message = error?.code === "drain_in_progress"
    ? I18n.t("destructiveDrainBusy")
    : (error?.message || I18n.t("requestFailed"));
  setStatus(`error: ${message}`);
  Toast.show({ message, duration: 6000, noticeKey: "destructive-blocked" });
  const anchor = $(anchorId);
  if (anchor?.parentElement) {
    let note = anchor.parentElement.querySelector(".destructive-error-note");
    if (!note) {
      note = document.createElement("p");
      note.className = "destructive-error-note";
      note.setAttribute("role", "alert");
      anchor.insertAdjacentElement("afterend", note);
    }
    note.textContent = message;
  }
}
function clearDestructiveError(anchorId) {
  $(anchorId)?.parentElement?.querySelector(".destructive-error-note")?.remove();
}
$("data-restore").addEventListener("click", async () => {
  const file = $("data-restore-file").files[0];
  if (!file) return;
  const confirmation = await Sheet.text({
    title: I18n.t("restoreDataQuestion"),
    subtitle: I18n.t("restoreDataDesc"),
    label: I18n.t("confirmation"),
    saveLabel: I18n.t("continue"),
    cancelLabel: I18n.t("cancel"),
    expect: I18n.t("phraseRestore"),
  });
  if (confirmation === null) return;
  clearDestructiveError("data-restore");
  const body = new FormData(); body.append("file", file);
  try {
    await afterVoiceStops("/api/data/restore", { method: "POST", body });
  } catch (error) {
    reportDestructiveError("data-restore", error);
    return;
  }
  $("data-restore-file").value = ""; $("data-restore-file").closest("label").dataset.file = "";
  syncRestoreButton();
  location.reload();
});
// The person types the words in their language; the server is sent its own.
function confirmDeletion(buttonId, title, subtitle, path, typed, confirmation, onDeleted) {
  $(buttonId)?.addEventListener("click", async () => {
    const answer = await Sheet.text({
      title: I18n.t(title),
      subtitle: I18n.t(subtitle),
      label: I18n.t("confirmation"),
      saveLabel: I18n.t("delete"),
      cancelLabel: I18n.t("cancel"),
      expect: I18n.t(typed),
    });
    if (answer === null) return;
    clearDestructiveError(buttonId);
    try {
      await afterVoiceStops(path, {
        method: "DELETE",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ confirmation }),
      });
    } catch (error) {
      reportDestructiveError(buttonId, error);
      return;
    }
    await onDeleted();
  });
}
confirmDeletion("data-delete", "deleteAllQuestion", "deleteAllDesc",
  "/api/data", "phraseDeleteAll", "DELETE EVERYTHING", () => location.reload());
confirmDeletion("account-delete", "deleteAccountQuestion", "deleteAccountDesc",
  "/api/auth/account", "phraseDeleteAccount", "DELETE MY ACCOUNT", () => location.replace("/signin.html"));

$("speaker").addEventListener("click", () => {
  speakerOverride = !speakerOverride;
  if (speakerOverride) {
    primePlaybackElements();
    playLiveReplies();
    void drainOwedArchivedReplies();
  } else {
    window.Companion?.stopPlayback?.();
    owedArchivedReplyQueue.length = 0;
    queuedArchivedReplyKeys.clear();
    currentlyPlayingArchivedKey = null;
  }
  applySpeaker();
  sendSpeakerOverride();
});

function isActiveChannel(candidate = channel) {
  return Boolean(
    candidate
    && candidate === channel
    && candidate === activeChannel
    && candidate.readyState === "open"
  );
}

function queueMicSenderTrack(route, track) {
  // Record intent before the asynchronous replacement so local capture never
  // mistakes an attached-but-pending sender for a safely detached one.
  route.desiredTrack = track;
  const revision = ++route.revision;
  const replacement = route.tail.catch(() => {}).then(() => {
    if (micSenderRoute !== route) {
      throw new DOMException("Microphone sender superseded", "AbortError");
    }
    if (revision !== route.revision || route.desiredTrack !== track) {
      return;
    }
    if (track && liveInputSuppressed()) {
      return;
    }
    if (route.sender.track === track) {
      route.appliedRevision = revision;
      return;
    }
    return route.sender.replaceTrack(track).then(() => {
      route.appliedRevision = revision;
    });
  });
  route.tail = replacement;
  return replacement;
}

async function settleMicSenderRoute(route) {
  while (true) {
    const revision = route.revision;
    try {
      await route.tail;
    } catch (error) {
      if (micSenderRoute === route && revision !== route.revision) continue;
      throw error;
    }
    if (micSenderRoute !== route) {
      throw new DOMException("Microphone sender superseded", "AbortError");
    }
    if (revision === route.revision) return;
  }
}

function reportHandsFreeRouteFailure(route, track) {
  if (!track || route !== micSenderRoute || track !== micTrack
    || route.desiredTrack !== track || liveInputSuppressed()) return;
  const button = $("hands-free");
  if (button?.getAttribute("aria-pressed") === "true") button.click();
  else window.Companion?.onMicMode?.("push");
  window.Companion?.setMicrophoneNotice?.("microphone_unavailable");
}

function setLiveInputEnabled(on) {
  const route = micSenderRoute;
  if (!route) return;
  try {
    applyMicMode();
    const desiredTrack = on && !liveInputSuppressed() ? micTrack : null;
    const replacement = queueMicSenderTrack(route, desiredTrack);
    applyMicMode();
    void replacement.catch((error) => {
      if (error?.name === "AbortError") return;
      console.warn("[live microphone routing failed]", error);
      reportHandsFreeRouteFailure(route, desiredTrack);
      applyMicMode();
    });
  } catch (error) {
    console.warn("[live microphone routing failed]", error);
  }
}

// A hands-free utterance refused for a full recovery queue stays off the live
// sender until the dock hears its quiet endpoint. Tied to the track, so a
// released microphone ends it.
let refusedHandsFreeTrack = null;
function handsFreeRefusalHeld() {
  return micTrack !== null && refusedHandsFreeTrack === micTrack;
}
function endRefusedHandsFreeUtterance() {
  if (!refusedHandsFreeTrack) return;
  refusedHandsFreeTrack = null;
  micInputPolicyLease += 1;
  void reconcileMicInputPolicy();
}
document.addEventListener("therapy:refused-utterance-ended", endRefusedHandsFreeUtterance);

// Hands-free speech is the capture graph's while one lives or is being built, onset confirmation
// and rejected sound included: on the live sender the server's VAD answers it as a turn of its
// own. It goes live only once capture is unavailable, or the graph cannot take this track.
function captureGraphOwnsHandsFree() {
  if (pushToTalk || (micTrack !== null && micTrack === captureRefusedTrack)) return false;
  return ledgerCapture(captureGraph)
    || (ledgerCapture(captureStandbyGraph) && !captureUnavailable)
    || captureGraphPromise !== null
    || (captureActiveGraphRecoveryPending && standbyPreparationPending);
}

function localCaptureDemanded() {
  return (
    captureGraphOwnsHandsFree()
    || nativeGesture !== null
    || stoppingTurns.some((record) => record.kind === "turn" && !record.done)
    || captureGraph?.ledger?.waitingForMicrophone === true
    || captureArmRequested
    || bufferedTurnMode !== null
    || liveReopenPending()
    || handsFreeRefusalHeld()
  );
}

function liveInputSuppressed() {
  return (
    hangUpInProgress()
    || pushToTalk
    || captureGraphOwnsHandsFree()
    || nativeGesture !== null
    || stoppingTurns.some((record) => record.kind === "turn" && !record.done)
    || captureGraph?.ledger?.waitingForMicrophone === true
    || handsFreeRefusalHeld()
    || pushCaptureOwned
    || bufferedTurnMode !== null
    || liveReopenPending()
  );
}

function micInputPolicyReady(route = micSenderRoute, track = micTrack) {
  if (!route) return true;
  const desiredTrack = liveInputSuppressed() ? null : track;
  return (
    route.desiredTrack === desiredTrack
    && route.sender.track === desiredTrack
    && route.appliedRevision === route.revision
  );
}

function applyMicMode() {
  captureGraph?.ledger?.refreshLive?.();
  if (!micTrack) return;
  if (liveInputSuppressed()) {
    const route = micSenderRoute;
    const captureNeedsTrack = localCaptureDemanded() || (
      pushCaptureOwned && captureStreamMode !== "idle"
    );
    micTrack.enabled = captureNeedsTrack && Boolean(
      !route
        || (
          route.sender.track === null
          && route.desiredTrack === null
          && route.appliedRevision === route.revision
        )
    );
    return;
  }
  if (localCaptureDemanded()) {
    micTrack.enabled = true;
    return;
  }
  micTrack.enabled = pushToTalk ? voiceInputRequested : true;
}

async function reconcileMicInputPolicy() {
  const lease = micInputPolicyLease;
  const route = micSenderRoute;
  const track = micTrack;
  const suppressed = liveInputSuppressed();
  const demanded = localCaptureDemanded();
  const desiredTrack = suppressed ? null : track;

  applyMicMode();
  if (!route) {
    return (
      lease === micInputPolicyLease
      && micTrack === track
      && liveInputSuppressed() === suppressed
      && localCaptureDemanded() === demanded
    ) ? "ready" : "stale";
  }
  try {
    if (
      route.sender.track !== desiredTrack
      || route.desiredTrack !== desiredTrack
    ) {
      queueMicSenderTrack(route, desiredTrack);
    }
    applyMicMode();
    await settleMicSenderRoute(route);
  } catch (error) {
    applyMicMode();
    if (error?.name === "AbortError") return "stale";
    console.warn("[live microphone routing failed]", error);
    reportHandsFreeRouteFailure(route, desiredTrack);
    return "failed";
  }
  applyMicMode();
  if (
    micSenderRoute !== route
    || micTrack !== track
  ) return "stale";
  if (!micInputPolicyReady(route, track)) {
    reportHandsFreeRouteFailure(route, desiredTrack);
    return "failed";
  }
  return (
    lease === micInputPolicyLease
    && liveInputSuppressed() === suppressed
    && localCaptureDemanded() === demanded
  ) ? "ready" : "stale";
}
if (window.Companion) {
  Companion.onMicMode = (mode, userChanged) => {
    const nextPushToTalk = mode === "push";
    if (!nextPushToTalk) dismissHoldToTalkHint();
    let policyChanged = pushToTalk !== nextPushToTalk;
    pushToTalk = nextPushToTalk;
    window.VoiceDock?.setHandsFree?.(!pushToTalk);
    if (pushToTalk && policyChanged && userSpeaking?.captureMode !== "manual") {
      const releasedTurn = Boolean(userSpeaking?.turnId && nativeRows.get(userSpeaking.turnId)?.released);
      userSpeakingEnded(userSpeaking?.turnId, releasedTurn ? "endpoint" : "cancelled");
      restoreReplyAfterHandsFree();
    }
    if (policyChanged && pushToTalk && nativeRows.get(externalNativeId)?.promoted === false) {
      finishExternalNativeGesture({detail: {cancelled: true}});
    }
    voiceInputRequested = !pushToTalk;
    if (!pushToTalk && userChanged) {
      primePlaybackElements();
      window.Companion?.setMicrophoneNotice?.(null, "microphone_unavailable");
      window.Companion?.setMicrophoneNotice?.(null, "not-ready");
      void startVoiceInput();
    }
    if (pushToTalk) {
      policyChanged ||= captureArmRequested;
      captureArmRequested = false;
      if (policyChanged) micInputPolicyLease += 1;
      applyMicMode();
      stopHandsFreePreRoll();
    } else {
      if (policyChanged) micInputPolicyLease += 1;
      applyMicMode();
      startHandsFreePreRoll();
    }
    void reconcileMicInputPolicy();
  };
  Companion.onHoldStart = () => {
    voiceInputRequested = true;
    if (!micTrack) void startVoiceInput();
    else applyMicMode();
  };
  Companion.onHoldEnd = () => {
    voiceInputRequested = false;
    applyMicMode();
  };
  Companion.onReplySilenced = (silenced) => {
    pauseSilencesReply = silenced;
    applySpeaker();
  };
}

// The companion renders the transport; this is the part of reacting to it that
// belongs here — telling the owner once, and putting the way back within reach.
// Announcing from here rather than from the attempt that failed is what makes
// "once" true: a failure the app is still recovering from never reaches this
// state, so there is nothing to withdraw when the recovery works.
Transport.subscribe((state, previous, cause) => {
  if (state === previous) return;
  // Idle is the absence of a conversation, not one a conversation reached, and
  // hanging up is already recorded where the session is finalized.
  if (state !== Transport.STATES.IDLE) {
    telemetry.enqueue({ name: "transport_state", outcome: state });
  }
  // The device saying the network is back is the one signal worth acting on
  // unprompted, because it is the only one that reports a fix rather than a
  // failure. Nothing is in flight to disturb: there is no peer.
  if (previous === Transport.STATES.OFFLINE && !peerConnectionId && openSessionId) {
    void startConversation().catch(observeConnectionRejection);
  }
  if (state !== Transport.STATES.FAILED) return;
  console.warn("[transport failed]", new Error(cause || "connection lost"));
  // No sentence from here. The banner names the cause and carries the remedy,
  // and a toast written without knowing the cause can only say something
  // general — which is how the owner ends up being told to check a network
  // that is working while the banner says the fault is ours.
  //
  // The live region is the exception, because it is not a second telling: the
  // banner, the label and the retry are all things to look at, and this is the
  // whole of what someone listening gets. Written once when the attempt opened
  // and never again, it went on saying the app was connecting long after the
  // app had stopped.
  setStatus(I18n.t("connectionFailed"), "mic-off");
  $("connect").hidden = false;
  // The banner speaks for every message waiting on the connection.
  for (const entry of audioTurnOutbox.values()) {
    if (!entry.undelivered || belongsElsewhere(entry)) continue;
    waitForAudioTurnAgain(entry);
    ensurePendingAudioTurnBubble(entry);
  }
  for (const [turnId, pending] of pendingDurableAudioTurns) {
    if (pending.toldAt != null) waitForDurableVoiceAgain(turnId, pending);
  }
  void refreshConnectLabel();
});

// A connection nothing has moved on for a while: a peer that never connected, one that
// connected and never carried, or one silent about a message. It has failed, and the next
// one follows.
function replaceConnection() {
  if (pc?.connectionState === "connected" && channel?.readyState !== "open") {
    sampleTransportProbe(pc, channel, "failed");
  }
  const attempt = connectionAttempt;
  cancelConnectionAttempt();
  // The peer keeps emitting states for as long as the page lives; marked
  // intentional, none of them speaks for the attempt that follows, and closed,
  // it stops burning the radio.
  if (pc) {
    intentionalConnections.add(pc);
    try {
      pc.close();
    } catch {
      /* already closed */
    }
  }
  // Arranged before the drop is published, which would read as a failure nobody is repairing.
  Reconnect.schedule(() => {
    if (connectionAttempt) return;
    void startConversation(attempt?.options, attempt?.conversationIntent)
      .catch(observeConnectionRejection);
  });
  Transport.observe({ peer: "failed" });
}
Reconnect.onStalled = replaceConnection;

$("transport-retry")?.addEventListener("click", () => {
  if ($("network-banner")?.dataset.cause === "microphone_unavailable") {
    if (micTrack?.readyState === "live") $("hands-free").click();
    else void startVoiceInput();
    return;
  }
  Reconnect.stop(); // the owner has taken over; our schedule is not theirs
  void startConversation().catch(observeConnectionRejection);
});

// The permission lives in browser chrome no page can open, so the most the app
// can do is say where it is. Which is a different sentence on every platform.
$("transport-permission-help")?.addEventListener("click", () => {
  Toast.show({ message: I18n.t("microphonePermissionHelp"), duration: 10000 });
});

// Calls are blocked, typing is not. Opening the composer is the whole remedy.
$("transport-text-only")?.addEventListener("click", () => {
  window.VoiceDock?.startTyping();
});

// Only a press-and-hold fallback suppresses endpointing; the dock closes the
// other modes itself.
document.addEventListener("therapy:voice-arm", () => {
  if (hangUpInProgress()) return;
  if (ledgerCapture(captureGraph)) armExternalNativeGesture();
  else if (!captureGraph && typeof captureRuntime !== "undefined") {
    pendingLedgerPress ??= {pressUs: captureClockUs(), mode: null, end: null};
  } else armAudioTurnPreRoll();
  void startVoiceInput();
});
document.addEventListener("therapy:voice-disarm", () => {
  if (pendingLedgerPress?.dockId) return;
  if (!pendingLedgerPress?.mode) pendingLedgerPress = null;
  mountGraphDockOnceNothingIsHeld();
  if (ledgerCapture(captureGraph)) finishExternalNativeGesture({detail: {cancelled: true}});
  else disarmAudioTurnPreRoll();
});
// From the moment a hang-up starts waiting until its conversation has ended. A
// turn begun then could reach the server after it retired the peer, unnamed. A
// conversation started meanwhile is another peer, and admits as usual.
function hangUpInProgress() {
  return disconnectAttempt !== null && disconnectAttempt.peerId === peerConnectionId;
}

function beginVoiceAdmission(event, mode, hydrated) {
  if (hangUpInProgress()) {
    // Refused as a full outbox is: the dock drops the gesture, nothing records.
    event.preventDefault();
    voiceInputRequested = false;
    disarmAudioTurnPreRoll();
    return false;
  }
  if (
    audioTurnStorageFull(Number(audioTurnAdmissionReserved))
  ) {
    event.preventDefault();
    voiceInputRequested = false;
    if (mode === "hands-free" && !pushToTalk && micTrack) {
      // Silences the attached sender now; the reconcile then detaches it.
      refusedHandsFreeTrack = micTrack;
      event.detail.refusedUntilQuiet = true;
      micInputPolicyLease += 1;
      void reconcileMicInputPolicy();
    }
    disarmAudioTurnPreRoll();
    showAudioTurnStorageFullNotice();
    return false;
  }
  audioTurnAdmissionReserved = true;
  if (hydrated) {
    audioTurnRecoveryUnavailableBubble?.remove();
    audioTurnRecoveryUnavailableBubble = null;
  }
  clearAudioTurnStorageFullNotice();
  failedVoiceGesturePending = false;
  failedCaptureRecoveryTurn = null;
  Turn.capture();
  if (pushToTalk && mode !== "hands-free") {
    pushCaptureOwned = true;
  }
  if (captureUnavailable) {
    audioTurnAdmissionReserved = false;
    if (mode === "hands-free" && !pushToTalk) {
      setLiveInputEnabled(true);
      // Live RTP has no ledger to report a first sound: the cue shows at the start, as before.
      window.Cues?.soundArrived?.();
    } else {
      heldTurnActive = false;
      pushCaptureOwned = false;
      voiceInputRequested = false;
      applyMicMode();
      Turn.endCapture();
      Turn.report(Turn.STATES.FAILED, "not_recorded");
      showAudioTurnCaptureFailedNotice();
      telemetry.enqueue({ name: "audio_turn_undelivered", outcome: "not_recorded" });
      event.preventDefault();
      return false;
    }
  } else {
    bufferedTurnMode = mode;
    if (!pushToTalk && mode === "hands-free" && pushCaptureOwned) {
      // The new buffered turn now suppresses RTP while the old push stop retires.
      pushCaptureOwned = false;
      micInputPolicyLease += 1;
    }
    if (mode === "hold") heldTurnActive = true;
    captureArmRequested = false;
    micInputPolicyLease += 1;
    const policyLease = micInputPolicyLease;
    void reconcileMicInputPolicy().then((settled) => {
      if (
        settled !== "ready"
        || policyLease !== micInputPolicyLease
        || bufferedTurnMode !== mode
      ) return;
      void startAudioTurnCapture(mode, policyLease);
    });
  }
  return true;
}

function clearPendingVoiceAdmission() {
  const request = pendingVoiceAdmission;
  pendingVoiceAdmission = null;
  if (request && voiceMicrophoneRequest?.admission === request) {
    const stream = voiceMicrophoneRequest.stream;
    cancelVoiceMicrophoneRequest();
    if (stream) releaseAdmissionMicrophone(stream);
  }
  return request;
}

function releaseAdmissionMicrophone(stream) {
  const [track] = stream.getAudioTracks();
  for (const streamTrack of stream.getTracks()) streamTrack.stop();
  if (micTrack !== track) return;
  micTrack = null;
  voiceMicrophoneEnabled = false;
  voiceCaptureWasLive = false;
  captureSourceLease += 1;
  if (captureGraph?.source?.track === track) {
    captureGraph.detach();
    syncCaptureGraphGlobals();
  }
  stopMicLevel();
  void reconcileMicInputPolicy();
}

function endPendingVoiceAdmission(event) {
  const request = clearPendingVoiceAdmission();
  if (!request) return;
  // The press ended before it became a recording: drop what it pre-rolled.
  if (bufferedTurnMode === null) disarmAudioTurnPreRoll();
  if (request.waitingForMicrophone && !event.detail?.cancelled) showAudioTurnCaptureFailedNotice();
}

document.addEventListener("therapy:voice-start", (event) => {
  const mode = event.detail?.mode;
  if (!["hold", "tap", "hands-free"].includes(mode)) return;
  if (mode === "hold" || mode === "hands-free") dismissHoldToTalkHint();
  if (pendingLedgerPress?.dockId) {
    event.detail.admission = false;
    event.preventDefault();
    return;
  }
  const previousFailure = failedExternalNative;
  function finishAdmission(admitted) {
    if (admitted && failedExternalNative === previousFailure) failedExternalNative = null;
    return admitted;
  }
  if (ledgerCapture(captureGraph)) {
    // An arm held while no graph existed belongs to this gesture, which the graph now takes.
    if (!pendingLedgerPress?.mode) pendingLedgerPress = null;
    mountGraphDockOnceNothingIsHeld();
    event.detail.admission = finishAdmission(startExternalNativeGesture(event, {latchedTap: true}));
    return;
  }
  // A graph is being rebuilt: the press waits for it. A press that would be refused anyway is.
  if (!captureGraph && typeof captureRuntime !== "undefined" && !captureUnavailable && !hangUpInProgress()
    && !audioTurnStorageFull()) {
    event.detail.admission = finishAdmission(holdLedgerPress(event));
    return;
  }
  const microphone = voiceMicrophoneRequest ? requestVoiceMicrophone() : null;
  const waitingForMicrophone = Boolean(microphone) || !micTrack;
  if (!waitingForMicrophone && audioTurnOutboxHydrationState === "ready") {
    event.detail.admission = finishAdmission(beginVoiceAdmission(event, mode, true));
    return;
  }
  const microphonePrepared = !microphone && !micTrack && prepareVoiceInput();
  clearPendingVoiceAdmission();
  const request = {waitingForMicrophone};
  pendingVoiceAdmission = request;
  const admission = (async () => {
    const hydrated = await audioTurnOutboxHydration;
    if (pendingVoiceAdmission !== request) return false;
    if (!hydrated) {
      showAudioTurnRecoveryUnavailableNotice();
      // No database means there can be no recovery admission to inspect or
      // extend. Keep the live call usable, but never hide that it is unprotected.
      const database = await audioTurnStorageDatabase;
      if (pendingVoiceAdmission !== request) return false;
      if (database) {
        pendingVoiceAdmission = null;
        event.preventDefault();
        voiceInputRequested = false;
        disarmAudioTurnPreRoll();
        return false;
      }
    }
    const ready = microphone ? await microphone : !waitingForMicrophone
      || (microphonePrepared && !hangUpInProgress() && await requestVoiceMicrophone(request));
    if (pendingVoiceAdmission !== request) return false;
    pendingVoiceAdmission = null;
    if (!ready) {
      disarmAudioTurnPreRoll();
      return false;
    }
    return finishAdmission(beginVoiceAdmission(event, mode, hydrated));
  })();
  event.detail.admission = admission;
});
document.addEventListener("therapy:voice-end", (event) => {
  if (failedExternalNative) {
    const {id, cancel} = failedExternalNative;
    failedExternalNative = null;
    if (event.detail?.cancelled) cancel(id, captureClockUs());
    return;
  }
  if (pendingLedgerPress?.dockId) {
    endPendingVoiceAdmission(event);
    return;
  }
  if (pendingLedgerPress?.coldPress) {
    endHeldPress(Boolean(event.detail?.cancelled || event.detail?.draft || event.detail?.lifecycle));
    return;
  }
  if (ledgerCapture(captureGraph)) {
    if (externalNativeId) finishExternalNativeGesture(event);
    else endPendingVoiceAdmission(event);
    return;
  }
  if (pendingLedgerPress?.mode && event.detail?.cancelled) {
    endHeldPress(true);
    return;
  }
  if (pendingLedgerPress?.mode === "hold") {
    endHeldPress(Boolean(event.detail?.cancelled));
    return;
  }
  if (pendingLedgerPress?.mode) {
    // Ended before the new graph came up: the replay closes it the same way.
    pendingLedgerPress.end = {cancelled: Boolean(event.detail?.cancelled),
      lifecycle: Boolean(event.detail?.lifecycle), atUs: captureClockUs()};
    return;
  }
  endPendingVoiceAdmission(event);
  const failedGesture = failedVoiceGesturePending;
  const failedDraft = failedCaptureRecoveryTurn;
  failedCaptureRecoveryTurn = null;
  failedVoiceGesturePending = false;
  const bufferedMode = bufferedTurnMode;
  if (bufferedTurnMode !== null || heldTurnActive) micInputPolicyLease += 1;
  bufferedTurnMode = null;
  audioTurnAdmissionReserved = false;
  heldTurnActive = false;
  applyMicMode();
  releaseTurnHold();
  // Three endings, not two. The dock says which: a gesture the owner abandoned,
  // a page context that ended under one still being held, or a deliberate
  // release. Only the last of them is a message; the first throws its recording
  // away and the middle keeps it without sending it.
  if (failedGesture) {
    if (failedDraft && event.detail?.cancelled) void discardUnsentAudioTurnDraft(failedDraft.turnId);
  } else if (event.detail?.cancelled === true) {
    // An abandoned gesture produced no turn to wait on, and delivers no audio.
    if (bufferedMode) cancelAudioTurnCapture();
    if (bufferedMode) setLiveInputEnabled(true);
    Turn.reset();
  } else if (event.detail?.lifecycle === true) {
    // Backgrounding ends the turn but neither abandons nor finishes it, so the
    // recording is preserved as an unsent draft — see
    // `preserveAudioTurnAsUnsentDraft` for why it is never put on the wire.
    // Nothing is outstanding afterwards: no turn was sent, so there is no reply
    // to wait for and no failure to report. The draft on screen is the account
    // of it. Without a buffered recording there is nothing local to preserve and
    // the live path already carried whatever it carried, which is a turn on the
    // wire like any other and stays narrated as one.
    if (bufferedMode) {
      preserveAudioTurnAsUnsentDraft();
      setLiveInputEnabled(true);
      Turn.reset();
    } else Turn.endCapture();
  } else {
    // Usually the worklet came up while the button was still down and the turn
    // recorded normally; `finishAudioTurnCapture` returns true and this is the
    // ordinary path. The exception is a gesture that began and ended entirely
    // before the worklet loaded — a quick word on a cold start — which captured
    // nothing at all. That turn cannot be delivered, but it must not disappear:
    // the owner pressed the button and spoke. Take it through to sending and fail
    // it out loud, so they see their message did not record and can retry it,
    // instead of a microphone that switched itself off without a word.
    const recorded = bufferedMode ? finishAudioTurnCapture() : true;
    Turn.endCapture();
    if (bufferedMode && recorded) {
      const stopping = newestStoppingTurn();
      if (stopping && !stopping.reopenLive) {
        stopping.reopenLive = true;
        micInputPolicyLease += 1;
      }
      applyMicMode();
      void reconcileMicInputPolicy();
    } else if (bufferedMode) {
      setLiveInputEnabled(true);
    }
    if (!recorded) {
      Turn.report(Turn.STATES.FAILED, "not_recorded");
      showAudioTurnCaptureFailedNotice();
      telemetry.enqueue({ name: "audio_turn_undelivered", outcome: "not_recorded" });
    }
  }
  if (releasePushCaptureOwnershipIfIdle()) {
    applyMicMode();
    void reconcileMicInputPolicy();
  }
  if (failedGesture && standbyPreparationPending) prepareStandbyWhenQuiet();
});
// Background voice continuity policy & tiered idle self-departure.
const BACKGROUND_AWAITING_IDLE_MS = 3 * 60 * 1000;
const BACKGROUND_HANDSFREE_IDLE_MS = 15 * 60 * 1000;
const BACKGROUND_IDLE_CHECK_MS = 15_000;
let backgroundIdleSince = null;
let backgroundIdleTimer = null;
let backgroundIdleDeparted = false;
let backgroundLockNoticePending = false;
let backgroundMicInterrupted = false;
let backgroundInterruptedLatchDraftId = null;
let lastBackgroundCaptureProgressAt = 0;
let lastTurnStateObserved = Turn.state;
let lastTurnStateChangeAt = performance.now();
Turn.subscribe(() => {
  if (Turn.state !== lastTurnStateObserved) {
    lastTurnStateObserved = Turn.state;
    lastTurnStateChangeAt = performance.now();
  }
});

// Closing the last input on Android can switch an ongoing reply from call to media
// volume. Keep the existing graph through release and playback. The dock still
// disables its input after the tail and the manual sender stays detached.
function keepAudioGraphOnHide() {
  if (backgroundCapturePermitted()) return true;
  return /Android/.test(navigator.userAgent) && !isHardLocked() && !backgroundIdleDeparted
    && !hangUpInProgress() && micTrack?.readyState === "live" && ledgerCapture(captureGraph)
    && !nativeGesture && !captureActive && !voiceInputRequested && !captureGraph.ledger.waitingForMicrophone
    && (hasNativeReleasedTurn() || hasActiveBackgroundProgress());
}

function backgroundCapturePermitted() {
  return Boolean(
    !isHardLocked()
    && !hangUpInProgress()
    && !backgroundIdleDeparted
    && (!pushToTalk || window.VoiceDock?.isLatched?.())
  );
}

let activeNetworkUploadRequests = 0;

// Genuine demonstrated background activity (advancing capture, active upload fetches,
// active turn within bounded wait, or active playback). Stale undelivered outbox entries,
// stalled latches, paused ordering barriers, or queued archives never defeat app-lock.
function hasActiveBackgroundProgress() {
  const now = performance.now();
  const activeTurnFresh = (
    Turn.state === Turn.STATES.SENDING
    || Turn.state === Turn.STATES.RECEIVED
    || Turn.state === Turn.STATES.TRANSCRIBING
    || Turn.state === Turn.STATES.ANSWERING
  ) && (now - lastTurnStateChangeAt < 90_000);
  const recentCapture = now - lastBackgroundCaptureProgressAt < 60_000;
  const advancingLatch = Boolean(window.VoiceDock?.isLatched?.() && recentCapture);
  const activeSpeech = Boolean(
    userSpeaking && (userSpeaking.captureMode !== "manual" || recentCapture)
  );
  return Boolean(
    activeSpeech
    || advancingLatch
    || activeTurnFresh
    || activeNetworkUploadRequests > 0
    || pendingTypedEchoes.length > 0
    || replyPlaying
    || window.Companion?.isPlayingArchived?.()
    || window.Companion?.hasActiveLiveSpeaking?.()
  );
}

function hasPendingBackgroundWork() {
  return Boolean(
    hasActiveBackgroundProgress()
    || queuedMessages.length > 0
    || audioTurnOutbox.size > 0
    || pendingDurableAudioTurns.size > 0
    || waitingAudioTurnBubbles.size > 0
    || owedArchivedReplyQueue.length > 0
  );
}

function backgroundIdleLimitMs() {
  if (!pushToTalk) {
    if (window.TherapyAccountGate?.hasLock?.()) {
      const lockMs = window.TherapyAccountGate.lockAfterSeconds() * 1000;
      return Math.min(BACKGROUND_HANDSFREE_IDLE_MS, lockMs);
    }
    return BACKGROUND_HANDSFREE_IDLE_MS;
  }
  return BACKGROUND_AWAITING_IDLE_MS;
}

function backgroundIdleExpired() {
  return backgroundIdleSince !== null && Date.now() - backgroundIdleSince >= backgroundIdleLimitMs();
}

function backgroundReconnectPermitted() {
  return Boolean(
    !isHardLocked()
    && !hangUpInProgress()
    && !backgroundIdleDeparted
    && (backgroundCapturePermitted() || hasPendingBackgroundWork())
  );
}

function backgroundSessionActive() {
  return Boolean(
    !isHardLocked()
    && !hangUpInProgress()
    && !backgroundIdleDeparted
    && (pc || peerConnectionId || connectionAttempt || Reconnect.recovering)
    && (backgroundCapturePermitted() || hasPendingBackgroundWork() || !backgroundIdleExpired())
  );
}

function stopBackgroundIdleMonitor() {
  if (backgroundIdleTimer !== null) {
    clearInterval(backgroundIdleTimer);
    backgroundIdleTimer = null;
  }
  backgroundIdleSince = null;
}

function checkBackgroundIdle() {
  if (!document.hidden) {
    stopBackgroundIdleMonitor();
    return;
  }
  if (!pc && !peerConnectionId && !connectionAttempt && !Reconnect.recovering) {
    stopBackgroundIdleMonitor();
    return;
  }
  if (hasActiveBackgroundProgress()) {
    backgroundIdleSince = null;
    window.TherapyAccountGate?.noteBackgroundActivity?.();
    return;
  }
  if (backgroundIdleSince === null) backgroundIdleSince = Date.now();
  if (Date.now() - backgroundIdleSince < backgroundIdleLimitMs()) return;
  stopBackgroundIdleMonitor();
  backgroundIdleDeparted = true;
  if (!pushToTalk && window.TherapyAccountGate?.hasLock?.()) {
    backgroundLockNoticePending = true;
    window.TherapyAccountGate.enforceBackgroundLock?.();
  } else if (!pushToTalk) {
    backgroundLockNoticePending = true;
  }
  void disconnectConversationForHiddenPage(null);
}

function startBackgroundIdleMonitor() {
  stopBackgroundIdleMonitor();
  backgroundIdleDeparted = false;
  if (hasActiveBackgroundProgress()) {
    window.TherapyAccountGate?.noteBackgroundActivity?.();
  } else {
    backgroundIdleSince = Date.now();
  }
  backgroundIdleTimer = setInterval(checkBackgroundIdle, BACKGROUND_IDLE_CHECK_MS);
}

Reconnect.setAllowHidden(() => backgroundReconnectPermitted());

// The dock distinguishes a lifecycle end from the pointer paths that really do
// abandon a gesture. `pagehide` remains a second chance to release the live-path
// hold when the browser tears the context down without delivering that event.
window.addEventListener("pagehide", releaseTurnHold);
window.addEventListener("pagehide", () => interruptLivePlayout());
window.addEventListener("pagehide", () => userSpeakingEnded(userSpeaking?.turnId, "lifecycle"));

// The account gate covers the page while the sign-in is locked. Benign hide uses
// `visualOnly: true` so background voice and playback continue; an actual lock
// (or startup/sign-out/account-change cover) stops the microphone and playback.
document.addEventListener("therapy:covered", (event) => {
  if (event?.detail?.visualOnly === true) return;
  stopBackgroundIdleMonitor();
  stopHiddenReplyRead();
  pendingSpokenReplies.clear();
  owedArchivedReplyQueue.length = 0;
  queuedArchivedReplyKeys.clear();
  interruptLivePlayout();
  applySpeaker();
  if (!botAudio.paused && botAudio.dataset.priming !== "true") botAudio.pause();
  syncMediaSessionState();
  revokeVoiceInput();
  const reached = ledgerCapture(captureGraph) && (captureGraph.source
    || [...nativeRows.values()].some(row => row.graph === captureGraph && !row.ended));
  window.VoiceDock?.endGestureForLifecycle();
  if (!pushToTalk) $("hands-free")?.click();
  if (micTrack) {
    releaseVoiceCaptureForEndedConversation({ persist: false });
    if (micSenderRoute) void queueMicSenderTrack(micSenderRoute, null).catch(() => {});
    micTrack.stop();
    micTrack = null;
    // The next press waits for the microphone again. Not on the worklet (Safari): there a press made
    // before the microphone is back was thrown away on release. Its ledger records it from the first
    // sound, and already keeps later sound out of a press let go before it.
    if (window.__therapyCaptureKind !== "worklet") voiceCaptureWasLive = false;
    stopMicLevel();
  } else if (reached) {
    retireNativeCapture();
  }
  // When an actual lock arrives while hidden, also tear down the peer so no
  // slot stays open behind a locked background screen; `therapy:uncovered`
  // reconnects quietly once the user unlocks.
  if (document.hidden && (peerConnectionId || connectionAttempt || pc)) {
    conversationWaitsForUnlock = true;
    void disconnectConversationForHiddenPage(null);
  }
});

document.addEventListener("therapy:uncovered", () => {
  applySpeaker();
  playLiveReplies();
  syncMediaSessionState();
  if (pc && voiceMicrophoneEnabled) void requestVoiceMicrophone();
  void loadConversationStyle();
  void syncPushIfGranted();
  if (!conversationWaitsForUnlock) return;
  conversationWaitsForUnlock = false;
  if (peerConnectionId || connectionAttempt) return;
  if (openSessionId || resumableSessionId) {
    void startConversation().catch(observeConnectionRejection);
  }
});
void loadConversationStyle();
void syncPushIfGranted();

/* The page's lifecycle has one visibilitychange listener, and it is this one.
 *
 * Switching tabs or apps (`document.hidden`) keeps an active conversation alive across
 * all four modes (hands-free, hold-to-talk, click-to-talk, and texting):
 * - An unlatched physical press-and-hold drafts cleanly and clears its mute token.
 * - Latched click-to-talk and hands-free keep capturing; released turns and typed
 *   messages keep uploading and receiving live voice replies.
 * - A non-destructive checkpoint flush runs immediately so silent iOS kills never lose data.
 * - Hard teardown (`pagehide`, `freeze`, actual lock, or background idle timeout) still
 *   performs full departure with `owner_left=true`.
 */
function parkVoiceCaptureForHiddenPage(event) {
  cancelVoiceMicrophoneRequest();
  const hide = event ? {timeStamp: event.timeStamp, observedAt: performance.now()} : undefined;
  const physicalEnded = window.VoiceDock?.endPhysicalHoldForHide?.() === true;
  if (physicalEnded) {
    clearTalkContactForHide();
    if (userSpeaking && !window.VoiceDock?.isLatched?.() && pushToTalk) {
      userSpeakingEnded(userSpeaking.turnId, "lifecycle");
    }
  } else {
    clearTalkContactForHide();
  }
  const waitingForNativeCut = hasNativeReleasedTurn();
  releaseVoiceCaptureForEndedConversation({
    persist: false,
    releaseStandby: true,
    drain: true,
    hide,
  });
  const stopHiddenMic = () => {
    if (!document.hidden || backgroundCapturePermitted()) return;
    if (micTrack) {
      if (micSenderRoute) void queueMicSenderTrack(micSenderRoute, null).catch(() => {});
      micTrack.stop();
      micTrack = null;
      stopMicLevel();
    }
  };
  if (waitingForNativeCut) {
    let timer;
    void Promise.race([whenStopsAnswered(), new Promise(resolve => {
      timer = setTimeout(resolve, AUDIO_TURN_ACK_DEADLINE_MS);
    })]).finally(() => {
      clearTimeout(timer);
      stopHiddenMic();
    });
  } else {
    stopHiddenMic();
  }
}

document.addEventListener("visibilitychange", event => {
  if (document.hidden) {
    if (!keepAudioGraphOnHide()) {
      parkVoiceCaptureForHiddenPage(event);
    }
    flushQueuedAudioTurns();
    captureRuntime?.flushCheckpoints?.();
    scheduleHiddenReplyRead();
    void telemetry.flush();
    if (pc || peerConnectionId || connectionAttempt || Reconnect.recovering || backgroundCapturePermitted()) {
      startBackgroundIdleMonitor();
    }
    return;
  }
  stopBackgroundIdleMonitor();
  stopHiddenReplyRead();
  const interrupted = conversationInterruptedByHide || backgroundIdleDeparted;
  conversationInterruptedByHide = false;
  backgroundIdleDeparted = false;
  if (backgroundInterruptedLatchDraftId) {
    const draftId = backgroundInterruptedLatchDraftId;
    backgroundInterruptedLatchDraftId = null;
    const retained = unsentAudioTurnDrafts.has(draftId)
      || captureRecoveryStore?.items?.().some(({record}) => record.id === draftId);
    if (retained) {
      window.Toast?.show?.({
        message: I18n.t("voiceRecordingInterruptedDraft"),
        duration: 6000,
        noticeKey: "recording-interrupted-draft",
      });
    }
  }
  if (backgroundLockNoticePending) {
    backgroundLockNoticePending = false;
    window.Toast?.show?.({
      message: I18n.t("handsFreeBackgroundStopped"),
      duration: 6000,
      noticeKey: "hands-free-background-stopped",
    });
  }
  if (captureGraph) resumeAudioCaptureGraph();
  if (backgroundMicInterrupted && voiceMicrophoneEnabled && !isHardLocked()) {
    backgroundMicInterrupted = false;
    if (!micTrack || micTrack.readyState !== "live") {
      if (micTrack) {
        micTrack.stop();
        micTrack = null;
        stopMicLevel();
      }
      void requestVoiceMicrophone();
    } else if (micTrack.muted) {
      const stalledTrack = micTrack;
      setTimeout(() => {
        if (document.hidden || isHardLocked() || micTrack !== stalledTrack || !stalledTrack.muted) return;
        if (micSenderRoute) void queueMicSenderTrack(micSenderRoute, null).catch(() => {});
        stalledTrack.stop();
        micTrack = null;
        stopMicLevel();
        void requestVoiceMicrophone();
      }, 250);
    }
  }
  playLiveReplies();
  void drainOwedArchivedReplies();
  for (const [turnId, pending] of pendingDurableAudioTurns) {
    if (pending.sessionId === openSessionId) void refreshDurableVoiceStatus(turnId);
  }
  // A transcript the reconnect below rebuilds from the server drops anything
  // that was never history, and a draft the owner has not sent is exactly that.
  ensureUnsentAudioTurnDraftBubbles();
  if (hiddenPageDisconnect) {
    // A quick return can beat the ACK wait and find the old peer technically
    // alive. Recheck after its promised teardown or no later visibility event
    // will exist to reconnect the conversation the owner has already returned to.
    const pendingDisconnect = hiddenPageDisconnect;
    // A switch the owner asks for meanwhile owns the reconnect; resuming the
    // conversation they just left would only be superseded by it.
    const switchSequence = conversationSwitchSequence;
    void pendingDisconnect.then(() => {
      if (document.visibilityState !== "visible") return;
      if (conversationSwitchSequence !== switchSequence) return;
      if (peerConnectionId || connectionAttempt) return;
      if (isHardLocked()) {
        if (interrupted) conversationWaitsForUnlock = true;
        return;
      }
      if (interrupted && (openSessionId || resumableSessionId)) {
        void startConversation().catch(observeConnectionRejection);
      }
    });
    return;
  }
  // Rebuild only the source-free standby. `startConversation` promotes and
  // resumes it if this page has a conversation to reconnect.
  if (!captureGraph) {
    void prepareStandbyCaptureGraph().catch((error) => {
      console.warn("[voice-turn standby warm-up failed]", error);
    });
  }
  if (pc && voiceMicrophoneEnabled && !micTrack && !isHardLocked()) {
    void requestVoiceMicrophone();
  }
  if (peerConnectionId || connectionAttempt) return;
  if (isHardLocked()) {
    if (interrupted) conversationWaitsForUnlock = true;
    return;
  }
  if (interrupted && (openSessionId || resumableSessionId)) {
    void startConversation().catch(observeConnectionRejection);
  }
});

function hasRefreshNetwork() {
  return navigator.onLine !== false && Transport.state !== "offline"
    && Transport.cause !== "server_unreachable";
}

function isSafeToRefresh() {
  const root = document.documentElement.classList;
  const focused = document.activeElement;
  const silentPeer = Boolean(peerConnectionId && botAudio.srcObject && !botAudioIsAudible());
  const { CAPTURING, CAPTURED, SENDING, RECEIVED, TRANSCRIBING, ANSWERING } = Turn.STATES;
  return !root.contains("therapy-covered")
    && (!window.TherapyAccountGate || window.TherapyAccountGate.settled === true)
    && !document.querySelector("[data-therapy-gate]")
    && pushToTalk === true && !voiceInputRequested
    && !window.VoiceDock?.isLatched?.()
    && !window.Companion?.isPlaying?.({ silentPeer }) && (botAudio.paused || botAudio.ended || silentPeer)
    && ![CAPTURING, CAPTURED, SENDING, RECEIVED, TRANSCRIBING, ANSWERING].includes(Turn.state)
    && !captureActive && !bufferedTurnMode && !captureArmRequested
    && !captureRequested && stoppingTurns.length === 0
    && nativeGesture === null && externalNativeId === null && nativeRows.size === 0
    && queuedMessages.length === 0 && pendingTypedEchoes.length === 0
    && audioTurnOutbox.size === 0 && pendingDurableAudioTurns.size === 0
    && unsentAudioTurnDrafts.size === 0 && landingsAwaitingView.size === 0
    && waitingAudioTurnBubbles.size === 0 && captureRuntime?.hydrated === true
    && captureRecoveryStore?.items().length === 0 && !captureRecoveryStore?.discardPending
    && !voiceOutbox?.hasPending()
    && pendingSettingsFlushes.size === 0 && settingsSavesInFlight === 0
    && $("text")?.value.trim() === ""
    && !document.querySelector(".session-card[data-renaming]")
    && !["INPUT", "TEXTAREA", "SELECT"].includes(focused?.tagName) && !focused?.isContentEditable
    && !window.Toast?.hasPendingAction?.();
}

function isSafeToAutoRefresh() {
  const root = document.documentElement.classList;
  return hasRefreshNetwork() && isSafeToRefresh()
    && !peerConnectionId && !connectionAttempt && !disconnectAttempt && !hiddenPageDisconnect
    && !conversationInterruptedByHide && !conversationWaitsForUnlock
    && !window.Reconnect?.recovering
    && micTrack === null
    && !localCaptureDemanded()
    && !window.Sheet?.isOpen?.() && !root.contains("sheet-open")
    && !document.querySelector("dialog[open], dialog:modal")
    && !root.contains("focus-active") && !root.contains("sessions-open") && !root.contains("memory-open")
    && workspaceLoadsInFlight === 0
    && !$("composer")?.classList.contains("typing")
    && !$("session-search")?.value.trim()
    && !freshConversationWanted
    && (openSessionId === null || openSessionId === resumableSessionId);
}

function reportWorkerRegistration(outcome) {
  telemetry.enqueue({ name: "sw_lifecycle", outcome });
}

if (window.AppUpdate) {
  window.AppUpdate.start({
    isSafeToAutoRefresh,
    isSafeToRefresh,
    isEmptyHome: () => openSessionId === null && !freshConversationWanted,
    getConnectionAttempt: () => connectionAttempt,
    hasNetwork: hasRefreshNetwork,
    reportRegistration: reportWorkerRegistration,
    flushTelemetry: () => telemetry.flush(),
  });
} else {
  navigator.serviceWorker?.register?.("/sw.js").then(
    () => reportWorkerRegistration("success"),
    () => reportWorkerRegistration("error"),
  );
}

// The browser already knows the timezone — no permission prompt, no
// coordinates, no network, IANA-correct, and it follows the OS when the owner
// travels. Asking for geolocation to set a clock would be a real privacy ask
// for information already in hand. Reported at launch rather than on
// connect, because opening a conversation no longer follows from connecting.
async function reportTimezone(action = "detect", zone = detectedTimezone()) {
  try {
    const send = () => fetch("/api/timezone", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ timezone: zone || "Etc/Unknown", action }),
    });
    const crisis = window.CrisisResources;
    const report = action === "detect" && crisis?.reportTimezone;
    const response = report ? await report(send) : await send();
    if (!report) {
      const country = response.headers.get("X-Therapy-Crisis-Country");
      if (country !== null) crisis?.setCountry?.(country || null);
    }
    if (!response.ok) throw new Error(`Request failed (${response.status})`);
    return await response.json();
  } catch (error) {
    // A clock that could not be reported is not worth interrupting anyone
    // over; the stored zone stays whatever it was.
    console.warn("[timezone report failed]", error);
    return null;
  }
}

function detectedTimezone() {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || "";
  } catch (error) {
    console.warn("[timezone detection unavailable]", error);
    return "";
  }
}

// Only ever *offers*. A zone the owner set by hand is never overwritten by
// detection, and a refusal is remembered server-side so the same suggestion
// cannot become a recurring prompt.
async function offerDetectedTimezone(state) {
  const sheet = globalThis.Sheet;
  if (!state?.suggested || !sheet?.open) return;
  const zone = String(state.suggested);
  const choice = await sheet.open({
    title: I18n.t("timezoneChanged", { zone: zoneLabel(zone) }),
    subtitle: I18n.t("timezoneChangedDesc", { current: zoneLabel(state.timezone) }),
    options: [{ id: "accept", label: I18n.t("timezoneSwitch", { zone: zoneLabel(zone) }) }],
    cancelLabel: I18n.t("timezoneKeep", { current: zoneLabel(state.timezone) }),
    cancelId: "decline",
  });
  if (choice === null) return;
  const answer = await reportTimezone(choice, zone);
  if (answer) DateGroups.setTimezone(answer.timezone);
}

// "Europe/Lisbon" is a database key, not a sentence. The city is the part a
// person recognises.
function zoneLabel(zone) {
  return String(zone || "").split("/").pop().replaceAll("_", " ");
}

void (async () => {
  const state = await reportTimezone();
  if (!state) return;
  // Grouping ("Today" / "Yesterday") has to agree with the zone the scheduler
  // uses, or a check-in lands under yesterday's heading.
  DateGroups.setTimezone(state.timezone);
  await offerDetectedTimezone(state);
})();
if (!window.CrisisResources) {
  $("crisis-resources-script")?.addEventListener("load", () => { void reportTimezone(); }, { once: true });
}
window.addEventListener("focus", () => { void reportTimezone(); });

function captureRoute() {
  const persona = chat.querySelector(".msg[data-persona]")?.dataset.persona
    || window.Companion?.pickedPersona?.();
  return {owner: conversationOwnershipToken, session: openSessionId, persona, accountId: voiceAccountId(),
    ownerGeneration: window.TherapyAccountGate?.ownerGeneration};
}

function voiceStreamCapture(graph) {
  const track = graph.source?.track;
  if (!track) return null;
  const settings = track.getSettings?.() ?? {};
  const ua = navigator.userAgent;
  const match = ua.match(/\b(EdgA?|EdgiOS|OPR)\/([\d.]+)/)
    ?? ua.match(/\b(Chrome|CriOS|Firefox|FxiOS)\/([\d.]+)/)
    ?? ua.match(/\b(Version)\/([\d.]+).*Safari\//);
  const family = {Edg: "edge", EdgA: "edge", EdgiOS: "edge", OPR: "opera", Chrome: "chrome",
    CriOS: "chrome", Firefox: "firefox", FxiOS: "firefox", Version: "safari"}[match?.[1]] ?? "unknown";
  const platform = /Android/.test(ua) ? "-android"
    : /iPhone|iPad|iPod/.test(ua) || navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1 ? "-ios" : "";
  return {
    kind: graph.kind,
    settings: {
      echoCancellation: typeof settings.echoCancellation === "boolean" ? settings.echoCancellation : null,
      noiseSuppression: typeof settings.noiseSuppression === "boolean" ? settings.noiseSuppression : null,
      autoGainControl: typeof settings.autoGainControl === "boolean" ? settings.autoGainControl : null,
      sampleRate: Number.isInteger(settings.sampleRate) && settings.sampleRate > 0 ? settings.sampleRate : null,
      channelCount: Number.isInteger(settings.channelCount) && settings.channelCount > 0 ? settings.channelCount : null,
    },
    browser: {family: family + platform, version: match?.[2] ?? "unknown"},
    resampler: {id: "capture-v61-sinc16", version: "1"},
    build: document.querySelector('meta[name="therapy-shell-version"]')?.content || "capture-v62",
  };
}

function voiceAccountId() {
  const gate = window.TherapyAccountGate;
  if (!VoiceStorage.current()) return undefined;
  return gate ? gate.accountId : null;
}

function captureClockUs() {
  return (performance.timeOrigin + performance.now()) * 1000;
}

function knownLegacyPublications(ready) {
  if (!ready) return null;
  for (const entry of audioTurnOutbox.values()) {
    if (!entry.ledger) reserveLegacyAudioTurn(entry.turnId);
  }
  return [];
}

// A kept recording, posted to its own conversation: "accepted" once the server holds it,
// "gone" when it never will (deleted conversation, conflicting, invalid or oversized audio),
// "refused" when it will not now, "retry" when no server, or only a starting or locked one,
// was there to say.
async function postKeptRecording(intent) {
  try {
    if (
      intent?.segmentCount > 0
      || (typeof stagedRecordingSegments !== "undefined" && stagedRecordingSegments.has(intent?.id))
    ) {
      return await postStitchedRecordingStatus(intent);
    }
    const response = await uploadVoiceTurn(intent);
    if (!response) return "retry";
    if (response.ok) return "accepted";
    if ([409, 410, 412, 413, 422].includes(response.status)) return "gone";
    return [401, 423, 429, 502, 503, 504].includes(response.status) ? "retry" : "refused";
  } catch {
    return "retry";
  }
}

// A released turn's audio, posted while its conversation is open: true once the server holds it.
// The channel carried 21-32 KB/s on the owner's phone, where this took 1.9 s for 1 MB.
// Multi-segment stitched recording staging for click-to-talk turns > 9 minutes.
const stagedRecordingSegments = new Map();
const discardedSegmentGroups = new Set();
const segmentedUploadBarriers = new Map();

function beginSegmentedUploadBarrier(groupId, sessionId = openSessionId) {
  if (!groupId || segmentedUploadBarriers.has(groupId)) return;
  let resolveBarrier;
  const promise = new Promise((resolve) => { resolveBarrier = resolve; });
  const uploadEntry = {
    sessionId: sessionId || null,
    ownershipToken: sessionId ? null : conversationOwnershipToken,
    segmented: true,
    promise,
  };
  inFlightVoiceUploads.add(uploadEntry);
  segmentedUploadBarriers.set(groupId, { uploadEntry, resolve: resolveBarrier });
}

function endSegmentedUploadBarrier(groupId) {
  const barrier = segmentedUploadBarriers.get(groupId);
  if (!barrier) return;
  segmentedUploadBarriers.delete(groupId);
  inFlightVoiceUploads.delete(barrier.uploadEntry);
  barrier.resolve();
}

function voiceUploadHeaders(accountId = null) {
  return {
    "X-Therapy-Account": accountId ?? "local",
    ...(accountId ? {"X-Therapy-Owner-Generation": window.TherapyAccountGate?.ownerGeneration ?? "original"} : {}),
  };
}

function sendDiscardSegmentsRequest(session, groupId, accountId = null) {
  if (!session || !groupId) return;
  void fetch(
    `/api/sessions/${encodeURIComponent(session)}/voice-segments/${encodeURIComponent(groupId)}`,
    {
      method: "DELETE",
      keepalive: true,
      headers: voiceUploadHeaders(accountId),
    },
  ).catch(() => {});
}

async function uploadVoiceSegment(session, groupId, segmentIndex, entry, accountId = null, signal = undefined) {
  if (discardedSegmentGroups.has(groupId)) return {ok: false, status: 0};
  if (entry.uploaded) return {ok: true, status: 202};
  if (!session || !navigator.onLine || voiceAccountId() !== accountId || !entry.pcm) {
    return {ok: false, status: 0};
  }
  if (entry.promise) return entry.promise;
  const group = stagedRecordingSegments.get(groupId);
  const groupSignal = group?.abort?.signal;
  const combinedSignal = signal && groupSignal && typeof AbortSignal.any === "function"
    ? AbortSignal.any([signal, groupSignal])
    : (signal || groupSignal);
  entry.promise = (async () => {
    activeNetworkUploadRequests += 1;
    try {
      const response = await fetch(
        `/api/sessions/${encodeURIComponent(session)}/voice-segments/${encodeURIComponent(groupId)}/${segmentIndex}`,
        {
          method: "POST",
          body: entry.pcm,
          signal: combinedSignal,
          headers: {"Content-Type": "application/octet-stream", ...voiceUploadHeaders(accountId)},
        },
      );
      if (discardedSegmentGroups.has(groupId) || group?.discarded) {
        if (response.ok) sendDiscardSegmentsRequest(session, groupId, accountId);
        return {ok: false, status: response.status};
      }
      if (response.ok) {
        entry.uploaded = true;
        // Free JS heap PCM ONLY if a durable fallback copy succeeded in IndexedDB;
        // otherwise keep RAM copy as the last recoverable copy until finalize commits.
        if (entry.persisted === true) entry.pcm = null;
        void captureRecoveryStore?.markSegmentUploaded?.(groupId, segmentIndex, entry.sha256);
        return {ok: true, status: response.status};
      }
      if (response.status === 413 || response.status === 507) {
        // Server segment capacity reached: stop rolling further segments and warn clearly.
        captureRuntime?.setSegmentUploadEnabled?.(false);
        showAudioTurnStorageFullNotice();
      }
      return {ok: false, status: response.status};
    } catch {
      return {ok: false, status: 0};
    } finally {
      activeNetworkUploadRequests = Math.max(0, activeNetworkUploadRequests - 1);
      entry.promise = null;
    }
  })();
  return entry.promise;
}

async function stageRolledSegment(effect) {
  const {groupId, segmentIndex, pcm, session, accountId = null} = effect;
  if (discardedSegmentGroups.has(groupId)) return;
  // Register synchronously BEFORE async hashing so a cancel mid-hash sees the group.
  let group = stagedRecordingSegments.get(groupId);
  if (!group) {
    group = {
      session: session || openSessionId,
      accountId,
      abort: new AbortController(),
      discarded: false,
      rolledCount: 0,
      segments: new Map(),
    };
    stagedRecordingSegments.set(groupId, group);
  }
  if (!group.session && (session || openSessionId)) group.session = session || openSessionId;
  const sha256 = await CaptureV62.pcmDigest(pcm);
  if (discardedSegmentGroups.has(groupId) || group.discarded || stagedRecordingSegments.get(groupId) !== group) {
    return;
  }
  const entry = {pcm, sha256, uploaded: false, persisted: false, isFinalTail: false, promise: null};
  group.segments.set(segmentIndex, entry);
  group.rolledCount = Math.max(group.rolledCount ?? 0, segmentIndex + 1);
  entry.persisted = await (captureRecoveryStore?.stageSegment?.(groupId, segmentIndex, pcm, sha256)
    ?? Promise.resolve(false));
  if (discardedSegmentGroups.has(groupId) || group.discarded || stagedRecordingSegments.get(groupId) !== group) {
    return;
  }
  if (group.session) {
    void uploadVoiceSegment(group.session, groupId, segmentIndex, entry, accountId);
  }
}

function flushStagedSegmentsForSession(sessionId) {
  if (!sessionId) return;
  for (const [groupId, group] of stagedRecordingSegments) {
    if (group.discarded || discardedSegmentGroups.has(groupId)) continue;
    if (!group.session) group.session = sessionId;
    if (group.session !== sessionId) continue;
    for (const [index, entry] of group.segments) {
      if (!entry.uploaded && entry.pcm) {
        void uploadVoiceSegment(sessionId, groupId, index, entry, group.accountId);
      }
    }
  }
}

function discardStagedSegments(groupId, sessionId = null) {
  rememberBounded(discardedSegmentGroups, groupId, 128);
  endSegmentedUploadBarrier(groupId);
  const group = stagedRecordingSegments.get(groupId);
  stagedRecordingSegments.delete(groupId);
  if (group) {
    group.discarded = true;
    group.abort?.abort();
  }
  void captureRecoveryStore?.clearStagedSegments?.(groupId);
  const targetSession = sessionId || group?.session || openSessionId;
  if (!group || !targetSession) return;
  sendDiscardSegmentsRequest(targetSession, groupId, group.accountId);
}

async function hydrateStagedGroup(groupId, session, accountId) {
  let group = stagedRecordingSegments.get(groupId);
  if (!group) {
    if (captureRecoveryStore && captureRecoveryStore.storageState === "opening") {
      await captureRecoveryStore.ready;
    }
    const persisted = await (captureRecoveryStore?.readStagedSegments?.(groupId) ?? Promise.resolve(null));
    if (persisted === null) return {unavailable: true, group: null};
    if (!persisted.length) return {unavailable: false, group: null};
    group = {
      session,
      accountId,
      abort: new AbortController(),
      discarded: false,
      rolledCount: 0,
      segments: new Map(),
    };
    for (const row of persisted) {
      group.segments.set(row.segmentIndex, {
        pcm: row.pcm,
        sha256: row.sha256,
        uploaded: row.uploaded === true,
        persisted: row.pcm !== null,
        isFinalTail: row.isFinalTail === true,
        promise: null,
      });
      if (!row.isFinalTail) {
        group.rolledCount = Math.max(group.rolledCount, row.segmentIndex + 1);
      }
    }
    stagedRecordingSegments.set(groupId, group);
  }
  return {unavailable: false, group};
}

async function postStitchedRecordingStatus(intent) {
  const {id, session, pcm, persona, accountId = null, signal, onset, captureMode, segmentCount} = intent;
  if (!session || !navigator.onLine || voiceAccountId() !== accountId) return "retry";
  beginSegmentedUploadBarrier(id, session);
  const {unavailable, group} = await hydrateStagedGroup(id, session, accountId);
  if (unavailable) return "retry";
  if (!group) {
    endSegmentedUploadBarrier(id);
    return "gone";
  }
  group.session = session;
  const inferredRolled = group.rolledCount ?? [...group.segments.values()].filter((s) => !s.isFinalTail).length;
  const count = Number.isSafeInteger(segmentCount) && segmentCount > 0 ? segmentCount : inferredRolled;
  const hasFinalTail = pcm instanceof Int16Array && pcm.length > 0;
  const finalIndex = count;
  if (hasFinalTail) {
    const finalSha = await CaptureV62.pcmDigest(pcm);
    const existingFinal = group.segments.get(finalIndex);
    if (!existingFinal || (!existingFinal.uploaded && existingFinal.sha256 !== finalSha)) {
      const finalEntry = {pcm, sha256: finalSha, uploaded: false, persisted: false, isFinalTail: true, promise: null};
      group.segments.set(finalIndex, finalEntry);
      finalEntry.persisted = await (captureRecoveryStore?.stageSegment?.(id, finalIndex, pcm, finalSha, {isFinalTail: true})
        ?? Promise.resolve(false));
    }
  }

  const totalSegments = hasFinalTail ? count + 1 : count;
  if (totalSegments <= 0) {
    endSegmentedUploadBarrier(id);
    return "gone";
  }
  const shaList = [];
  for (let i = 0; i < totalSegments; i += 1) {
    const seg = group.segments.get(i);
    if (!seg) {
      endSegmentedUploadBarrier(id);
      return "gone";
    }
    if (!seg.uploaded) {
      if (!seg.pcm) {
        const persisted = await (captureRecoveryStore?.readStagedSegments?.(id) ?? Promise.resolve(null));
        if (persisted === null) return "retry";
        const match = persisted.find((row) => row.segmentIndex === i && row.pcm);
        if (match) seg.pcm = match.pcm;
      }
      if (!seg.pcm) {
        endSegmentedUploadBarrier(id);
        return "gone";
      }
      const res = await uploadVoiceSegment(session, id, i, seg, accountId, signal);
      if (!res.ok) {
        if ([410, 412, 422].includes(res.status)) {
          endSegmentedUploadBarrier(id);
          return "gone";
        }
        if ([413, 507].includes(res.status)) {
          endSegmentedUploadBarrier(id);
          return "refused";
        }
        return "retry";
      }
    }
    shaList.push(seg.sha256);
  }
  activeNetworkUploadRequests += 1;
  let response;
  try {
    response = await fetch(
      `/api/sessions/${encodeURIComponent(session)}/voice-segments/${encodeURIComponent(id)}/finalize`,
      {
        method: "POST",
        signal,
        headers: {"Content-Type": "application/json", ...voiceUploadHeaders(accountId)},
        body: JSON.stringify({
          total_segments: totalSegments,
          segment_sha256s: shaList,
          turn_id: id,
          persona: persona || null,
          capture_mode: captureMode || "manual",
          existing: false,
          ...(onset?.client_session_epoch_id ? {client_session_epoch_id: onset.client_session_epoch_id} : {}),
          ...(Number.isFinite(onset?.onset_mono_ms) ? {onset_mono_ms: onset.onset_mono_ms} : {}),
        }),
      },
    );
  } finally {
    activeNetworkUploadRequests = Math.max(0, activeNetworkUploadRequests - 1);
  }
  if (response.ok) {
    stagedRecordingSegments.delete(id);
    endSegmentedUploadBarrier(id);
    void captureRecoveryStore?.clearStagedSegments?.(id);
    return "accepted";
  }
  if (response.status === 409) {
    const payload = await response.json().catch(() => null);
    const missing = Array.isArray(payload?.missing_segments) ? payload.missing_segments : null;
    if (missing?.length) {
      // Recover from RAM first before consulting IndexedDB so IDB unavailability
      // never blocks immediate retry when PCM is already resident in memory.
      const needsIdb = missing.some((idx) => {
        const seg = group.segments.get(idx);
        return !seg?.pcm && !(hasFinalTail && idx === finalIndex);
      });
      let byIndex = new Map();
      if (needsIdb) {
        const persisted = await (captureRecoveryStore?.readStagedSegments?.(id) ?? Promise.resolve(null));
        if (persisted === null) return "retry";
        byIndex = new Map(persisted.map((row) => [row.segmentIndex, row]));
      }
      let allRecoverable = true;
      for (const idx of missing) {
        const seg = group.segments.get(idx);
        const restoredPcm = seg?.pcm || (hasFinalTail && idx === finalIndex ? pcm : null) || byIndex.get(idx)?.pcm || null;
        if (!seg || !restoredPcm) {
          allRecoverable = false;
          break;
        }
        seg.pcm = restoredPcm;
        seg.uploaded = false;
      }
      if (allRecoverable) return "retry";
    }
    stagedRecordingSegments.delete(id);
    endSegmentedUploadBarrier(id);
    void captureRecoveryStore?.clearStagedSegments?.(id);
    return "gone";
  }
  if (response.status === 507) {
    showAudioTurnStorageFullNotice();
    endSegmentedUploadBarrier(id);
    return "refused";
  }
  if (response.status === 413) {
    showAudioTurnStorageFullNotice();
    stagedRecordingSegments.delete(id);
    endSegmentedUploadBarrier(id);
    void captureRecoveryStore?.clearStagedSegments?.(id);
    return "gone";
  }
  if ([410, 412, 422].includes(response.status)) {
    stagedRecordingSegments.delete(id);
    endSegmentedUploadBarrier(id);
    void captureRecoveryStore?.clearStagedSegments?.(id);
    return "gone";
  }
  if ([401, 423, 429, 502, 503, 504].includes(response.status)) return "retry";
  endSegmentedUploadBarrier(id);
  return "refused";
}

async function postStitchedRecording(intent) {
  return (await postStitchedRecordingStatus(intent)) === "accepted";
}

async function postReleasedTurn(intent) {
  try {
    if (intent?.segmentCount > 0) return await postStitchedRecording(intent);
    return (await uploadVoiceTurn(intent, true))?.ok === true;
  } catch {
    return false;
  }
}

function uploadVoiceTurn({id, session, pcm, persona, accountId = null, signal, onset, captureMode}, existing = false) {
  if (!navigator.onLine || voiceAccountId() !== accountId) return null;
  const query = new URLSearchParams(onset);
  if (existing) query.set("existing", "1");
  if (persona) query.set("persona", persona);
  if (captureMode) query.set("capture_mode", captureMode);
  const search = query.toString();
  const suffix = search ? `?${search}` : "";
  const request = fetch(`/api/sessions/${encodeURIComponent(session)}/voice-turns/${encodeURIComponent(id)}${suffix}`, {
    method: "POST", body: pcm, signal,
    headers: {
      "Content-Type": "application/octet-stream", "X-Therapy-Account": accountId ?? "local",
      ...(accountId ? {"X-Therapy-Owner-Generation": window.TherapyAccountGate.ownerGeneration ?? "original"} : {}),
    },
  });
  const uploadEntry = {
    sessionId: session || null,
    ownershipToken: session ? null : conversationOwnershipToken,
    promise: null,
  };
  if (typeof activeNetworkUploadRequests === "number") activeNetworkUploadRequests += 1;
  uploadEntry.promise = request
    .catch(() => {})
    .finally(() => {
      if (typeof activeNetworkUploadRequests === "number") {
        activeNetworkUploadRequests = Math.max(0, activeNetworkUploadRequests - 1);
      }
      inFlightVoiceUploads.delete(uploadEntry);
    });
  inFlightVoiceUploads.add(uploadEntry);
  return request;
}

async function askTurnComplete(pcm, signal) {
  if (!navigator.onLine) return {decision: "commit", probability: null, provenance: "offline"};
  const response = await fetch("/api/voice/turn-complete", {
    method: "POST", headers: {"Content-Type": "audio/pcmu"}, body: CaptureV62.encodeMuLaw(pcm), signal,
  });
  if (response.ok) {
    const result = await response.json();
    const {decision, probability} = result ?? {};
    if ((decision === "commit" || decision === "extend")
      && Number.isFinite(probability) && probability >= 0 && probability <= 1) {
      return {decision, probability, provenance: "model"};
    }
  }
  return {decision: "commit", probability: null, provenance: response.status === 503 ? "unavailable" : "error"};
}

function keptRecordingSettled({id, session, outcome, captureMode}) {
  if (captureMode === "hands_free") handsFreeTurns.add(id);
  const waiting = waitingAudioTurnBubbles.get(id);
  waitingAudioTurnBubbles.delete(id);
  const alreadyRendered = Boolean(
    chat.querySelector(`.msg.user[data-client-turn-id="${CSS.escape(id)}"]:not([data-voice-pending])`),
  );
  const sameScreen = Boolean(
    session
    && (session === openSessionId
      || (openSessionId === null
        && (waiting?.owner === conversationOwnershipToken || resumableSessionId === session))),
  );
  if (
    outcome === "accepted"
    && sameScreen
    && !alreadyRendered
    && !pendingDurableAudioTurns.has(id)
  ) {
    if (openSessionId === null) setOpenSession(session);
    serverHeldAudioTurns.add(id);
    const bubble = waiting?.bubble?.isConnected
      ? waiting.bubble
      : addMessage("user", I18n.t("voiceMessageTranscribing"), null, null, null, { scroll: true });
    bubble.dataset.clientTurnId = id;
    delete bubble.dataset.voiceUndelivered;
    delete bubble.dataset.voiceUnheard;
    const pending = {
      bubble,
      sessionId: session,
      statusTimer: null,
      pendingSince: waiting?.pendingSince ?? performance.now(),
    };
    setVoiceStatus(bubble, "voiceMessageTranscribing");
    bubble.dataset.voicePending = "true";
    bubble.dataset.voiceTranscribing = "true";
    pendingDurableAudioTurns.set(id, pending);
    scheduleDurableVoiceResolution(id, pending);
  } else {
    waiting?.bubble?.remove();
  }
  if (outcome !== "accepted" || session !== openSessionId || peerConnectionId) return;
  // No channel to bring its words: they are read into the transcript as it stands.
  if (pendingDurableAudioTurns.has(id)) void refreshDurableVoiceStatus(id);
  else void readConversation(session);
}

function isManualReviewRecoveryDraft(record) {
  const effect = record?.effect;
  if (!effect) return false;
  if (effect.segmentFault) return true;
  return effect.disposition === "unsent-partial" && (effect.latched === true || effect.segmentCount > 0);
}

function reconcileManualRecoveryDraftCards() {
  if (!captureRecoveryStore) return;
  const accountId = voiceAccountId();
  for (const {record} of captureRecoveryStore.items()) {
    if (!isManualReviewRecoveryDraft(record)) continue;
    if ((record.accountId ?? null) !== (accountId ?? null)) continue;
    if (record.session && openSessionId && record.session !== openSessionId) continue;
    if (unsentAudioTurnDrafts.has(record.id)) continue;
    rememberUnsentAudioTurnDraft({
      turn_id: record.id,
      session_id: record.session ?? openSessionId,
      ownership_token: record.owner ?? conversationOwnershipToken,
      created_at: record.createdAt ?? Date.now(),
      createdAt: record.createdAt ?? Date.now(),
      nativeRecoveryDraft: true,
      segmentCount: record.effect.segmentCount ?? 0,
      capture_unconfirmed: Boolean(record.effect.segmentFault),
    });
  }
}

function initializeCaptureRuntime() {
  captureRecoveryStore = new CaptureV62.RecoveryStore({accountReady: window.TherapyAccountGate?.accountReady});
  captureRecoveryStore.subscribe(() => {
    clearAudioTurnStorageFullNotice();
    reconcileManualRecoveryDraftCards();
  });
  void captureRecoveryStore.ready.then(() => {
    reconcileManualRecoveryDraftCards();
  });
  captureRuntime = new CaptureV62.CaptureRuntime({
    store: captureRecoveryStore,
    legacy: audioTurnOutboxHydration.then(knownLegacyPublications),
    route: captureRoute,
    onEffect: applyCaptureEffect,
    resolutionBudgetMs: AUDIO_TURN_PENDING_RESOLUTION_BUDGET_MS,
    post: postReleasedTurn,
    stream: new CaptureV62.VoiceStreamTransport({
      onReady: () => { captureRuntime.resetTurnChecks(); captureRuntime.pump(); },
      onOutcome: applyVoiceIntakeOutcome,
    }),
    checkTurn: askTurnComplete,
    captureOnset: window.PresentationReceipts.onset,
  });
  const segmentSeconds = Number.isFinite(window.__therapyManualSegmentSeconds)
    && window.__therapyManualSegmentSeconds > 0
    ? window.__therapyManualSegmentSeconds : undefined;
  captureRuntime.meterPolicy({replyPlaying, ...(segmentSeconds ? {segmentSeconds} : {})});
  voiceOutbox = new CaptureV62.VoiceOutbox({
    store: captureRecoveryStore,
    route: captureRoute,
    post: postKeptRecording,
    settled: keptRecordingSettled,
    publications: keptPublications,
    blocked: (id, record) => captureRuntime.blocksRecovery(id, record, waitingForVoiceReplay),
    accountId: voiceAccountId,
  });
  setTimeout(releaseVoiceReconnectWait, AUDIO_TURN_PENDING_RESOLUTION_BUDGET_MS);
  document.addEventListener("therapy:account-changed", () => {
    if (voiceAccountId() === undefined) voiceOutbox.pause();
    else voiceOutbox.retryNow();
  });
  window.addEventListener("online", () => {
    captureRuntime.resetTurnChecks();
    voiceOutbox.retryNow();
    if (openSessionId) flushStagedSegmentsForSession(openSessionId);
  });
}

// One dock listens at a time. A press the rebuild dock holds stays with it until the press is
// replayed into the graph, which then mounts its own dock with that press (replayLedgerPress).
function mountNativeDock(graph, held = null) {
  if (rebuildDock && pendingLedgerPress && !pendingLedgerPress.end) return;
  closeRebuildDock();
  const dock = graph.ledger.mountDock({handsFree: !pushToTalk, held, onQuickTap: showHoldToTalkHint});
  window.VoiceDock = bindVoiceDock(dock);
}

function retireNativeCapture({failed = false, drain = false, atUs, hide} = {}) {
  const graph = captureGraph;
  if (!ledgerCapture(graph)) return;
  const owner = conversationOwnershipToken;
  if (failed && [...nativeRows.values()].some(row => row.graph === graph && row.promoted)
    && (Turn.state === Turn.STATES.CAPTURING || Turn.state === Turn.STATES.SENDING)) Turn.reset();
  const cancel = failed ? (id, atUs) => {
    if (owner !== conversationOwnershipToken || !captureRecoveryStore.discard(id)) return;
    graph.ledger.input({type: "cancel", id, atUs});
  } : null;
  if (cancel && externalNativeId) failedExternalNative = {id: externalNativeId, cancel};
  if (nativeGesture !== null) captureRuntime.disarm(nativeGesture);
  // Every begin gets its end: a held turn parked here is a draft at most, so its opening closes
  // while the channel can still carry it. A released turn keeps its slot for its cut.
  for (const [id, row] of nativeRows) {
    if (row.graph === graph && !row.ended) captureRuntime.closeOpening(id);
  }
  graph.park(cancel, drain, graph.kind === "worklet" ? atUs : undefined, hide);
  captureGraph = null;
  nativeGesture = null;
  externalNativeId = null;
  syncCaptureGraphGlobals();
  // A press held for this graph ends with it, unless the graph failed: then the next graph takes it.
  if (!failed) rebuildDock?.endGestureForLifecycle();
  // Parking closed the graph's dock; with no graph the rebuild dock holds the composer and the halo.
  mountRebuildDock();
  resolveNativeMicrophone(graph);
  applyMicMode();
}

function applyNativeInput(graph, event) {
  const {type, id} = event;
  if (type === "arm" || type === "late-input") {
    if (audioTurnStorageFull()) {
      if (event.mode === "auto" && !pushToTalk && micTrack) {
        refusedHandsFreeTrack = micTrack;
        micInputPolicyLease += 1;
        void reconcileMicInputPolicy();
      }
      showAudioTurnStorageFullNotice();
      return {type: "cancel"};
    }
    window.Companion?.setMicrophoneNotice?.(null, "not-ready");
    pendingCaptureFailure?.abort();
    nativeRows.set(id, {graph, mode: null, promoted: false, ended: false, pressUs: event.pressUs, ...captureRoute()});
    nativeGesture = id;
    micInputPolicyLease += 1;
    applyMicMode();
    Reconnect.now();
    if (event.mode === "manual" && (!micTrack || voiceMicrophoneRequest)) void startVoiceInput();
    void reconcileMicInputPolicy();
  } else if (type === "promote") {
    if (event.mode === "hold") dismissHoldToTalkHint();
    const row = nativeRows.get(id);
    if (row && event.latched === true) row.latched = true;
  } else if (type === "release" || type === "cancel" || type === "draft") {
    if (type === "cancel") {
      rememberBounded(discardedSegmentGroups, id, 128);
      if (stagedRecordingSegments.has(id)) discardStagedSegments(id);
    }
    if (type === "draft") dismissHoldToTalkHint();
    const row = nativeRows.get(id);
    const blocked = type === "release" && row?.promoted && !row.policyAdmitted && !micInputPolicyReady();
    userSpeakingEnded(id, type === "release" && !blocked ? "endpoint" : "cancelled");
    // A draft sends no audio: its opening is closed now, while the channel can still carry the end.
    if (type === "draft") captureRuntime.closeOpening(id);
    if (row) {
      row.ended = true;
      row.released = type === "release" && !blocked;
      if (type === "release") {
        if (!blocked) {
          rememberBounded(thisPageOwedClientTurnIds, id);
          expectSpokenReply(id);
          if (stagedRecordingSegments.has(id)) beginSegmentedUploadBarrier(id, openSessionId);
        }
        row.releaseUs = event.atUs ?? captureClockUs();
        row.unheard = !graph.source;
      }
    }
    // A released turn waiting on a channel still opening waits as a typed message does:
    // within the grace, then one bounded recovery.
    if (row?.released && (channel?.readyState === "connecting" || channelAwaitsItsName(channel))) {
      connectUnlessChannelIsOpening();
    }
    if (nativeGesture === id) {
      nativeGesture = null;
      if (blocked) {
        if (briefPress(row)) Turn.reset();
        else Turn.captureFailed();
      } else if (type === "release") {
        Turn.endCapture();
        sendingNativeTurn = id;
        if (
          !hangUpInProgress()
          && !waitingAudioTurnBubbles.has(id)
          && !audioTurnOutbox.has(id)
          && !pendingDurableAudioTurns.has(id)
        ) {
          const bubble = addMessage("user", I18n.t("voiceMessageSending"), null, null, null, { scroll: true });
          setVoiceStatus(bubble, "voiceMessageSending");
          bubble.dataset.voicePending = "true";
          bubble.dataset.clientTurnId = id;
          waitingAudioTurnBubbles.set(id, {
            bubble,
            owner: conversationOwnershipToken,
            sessionId: openSessionId,
            pendingSince: performance.now(),
          });
        }
      } else if (row?.promoted && Turn.state === Turn.STATES.CAPTURING) Turn.reset();
      releaseTurnHold();
    }
    if (blocked) return {...event, type: "cancel", reason: "sender_not_ready"};
  }
}

function hasNativeReleasedTurn() {
  return [...nativeRows.values()].some(row => row.released);
}

function resolveNativeMicrophone(graph) {
  for (const row of nativeRows.values()) if (row.graph === graph) row.micReady?.();
}

async function admitNativeGesture(graph, {id, mode}) {
  const row = nativeRows.get(id);
  if (!row || row.graph !== graph || hangUpInProgress()) return false;
  if (!captureRuntime.hydrated) {
    if (!await captureRuntime.ready) {
      showAudioTurnRecoveryUnavailableNotice();
      return false;
    }
    if (row.ended || !nativeRows.has(id) || hangUpInProgress()) return false;
  }
  if (audioTurnStorageFull(-1)) {
    showAudioTurnStorageFullNotice();
    return false;
  }
  row.mode = mode;
  row.promoted = true;
  const captureMode = mode === "hands-free" ? "hands_free" : "manual";
  if (mode === "hands-free") handsFreeTurns.add(id);
  if (!row.ended) userSpeakingBegan(id, captureMode);
  if (!row.ended && nativeGesture === id) {
    Turn.capture();
    if (row.sounded) window.Cues?.soundArrived?.();
  }
  if (!graph.source && captureGraph === graph) {
    await new Promise(resolve => { row.micReady = resolve; });
    row.micReady = null;
  }
  if (!graph.source || graph !== captureGraph || !nativeRows.has(id)
    || row.owner !== conversationOwnershipToken) {
    userSpeakingEnded(id, "cancelled");
    return false;
  }
  await reconcileMicInputPolicy();
  row.policyAdmitted = micInputPolicyReady() && graph === captureGraph && nativeRows.has(id)
    && row.owner === conversationOwnershipToken;
  if (!row.policyAdmitted) userSpeakingEnded(id, "cancelled");
  window.Companion?.setMicrophoneNotice?.(null, "starting");
  return row.policyAdmitted;
}

function isReleasedDraft(effect) {
  return effect.type === "draft" && !effect.segmentFault
    && ["unsent-incomplete", "unsent-complete"].includes(effect.disposition);
}

function applyGraphEffect(graph, effect) {
  if (effect.type === "floor-heartbeat") {
    lastBackgroundCaptureProgressAt = performance.now();
    if (userSpeaking?.turnId === effect.id) {
      sendUserSpeaking(true, "heartbeat", userSpeaking, effect.sampleOffset);
    }
    if (document.hidden) window.TherapyAccountGate?.noteBackgroundActivity?.();
    return;
  }
  if (effect.type === "segment-ready") {
    lastBackgroundCaptureProgressAt = performance.now();
    if (document.hidden) window.TherapyAccountGate?.noteBackgroundActivity?.();
    void stageRolledSegment(effect);
    return;
  }
  if (effect.type === "draft") {
    const manualReviewDraft = Boolean(
      effect.segmentFault
      || (effect.disposition === "unsent-partial" && (effect.latched === true || effect.segmentCount > 0 || nativeRows.get(effect.id)?.latched))
    );
    if (manualReviewDraft) {
      rememberUnsentAudioTurnDraft({
        turn_id: effect.id,
        session_id: effect.session ?? openSessionId,
        ownership_token: effect.owner ?? conversationOwnershipToken,
        created_at: Date.now(),
        createdAt: Date.now(),
        nativeRecoveryDraft: true,
        segmentCount: effect.segmentCount ?? 0,
        capture_unconfirmed: Boolean(effect.segmentFault),
      });
      if (document.hidden) backgroundInterruptedLatchDraftId = effect.id;
    }
  }
  if (effect.type === "discarded" || effect.type === "not-recorded" || effect.type === "refused") {
    for (const id of effect.ids ?? [effect.id]) {
      rememberBounded(discardedSegmentGroups, id, 128);
      if (stagedRecordingSegments.has(id)) discardStagedSegments(id, effect.session);
    }
  }
  if (effect.type === "detector" && effect.edge === "barge-candidate") {
    if (graph === captureGraph) {
      if (effect.active) bargeInConfirmed = false;
      if (!bargeInConfirmed) duckReply(effect.active && replyPlaying);
    } else if (!effect.active && !bargeInConfirmed) {
      duckReply(false);
    }
  }
  if (graph === captureGraph && effect.type === "detector" && effect.edge === "onset" && replyPlaying) {
    bargeInConfirmed = true;
    interruptLivePlayout();
  }
  if (graph === captureGraph && effect.type === "detector" && effect.edge === "endpoint") {
    endRefusedHandsFreeUtterance();
  }
  if (effect.type === "ready" && graph === captureGraph) prepareStandbyWhenQuiet();
  if (graph === captureGraph && (effect.type === "native-first-pcm" || effect.type === "render-first-pcm")) {
    voiceCaptureWasLive = true;
    silentEngineReplaced = false;
    reportCaptureBackend(graph, "success", null, effect);
  }
  if (effect.type === "sealed" && effect.dropoutCount > 0 && telemetry.enqueue({
    name:"audio_capture_dropout", outcome:"success", dropout_count:effect.dropoutCount,
  })) void telemetry.flush();
  if (effect.type === "level") graph.level = effect.level;
  if (effect.type === "sound" && nativeRows.has(effect.id)) {
    nativeRows.get(effect.id).sounded = true;
    if (nativeGesture === effect.id && nativeRows.get(effect.id).promoted) window.Cues?.soundArrived?.();
  }
  if (effect.type === "fault") handleCaptureGraphFailure(graph, effect.reason);
  if (["sealed", "draft", "overlap", "discarded", "not-recorded", "refused", "capture-abandoned"].includes(effect.type)) {
    for (const id of effect.ids ?? [effect.id]) {
      userSpeakingEnded(id, effect.type === "sealed" ? "endpoint" : "cancelled");
      if (effect.type === "capture-abandoned") {
        waitingAudioTurnBubbles.get(id)?.bubble.remove();
        waitingAudioTurnBubbles.delete(id);
      }
      const row = nativeRows.get(id);
      if (effect.type !== "sealed" && !isReleasedDraft(effect)) row?.cancelHandoff?.();
      row?.micReady?.();
      nativeRows.delete(id);
      if (nativeGesture === id) {
        nativeGesture = null;
        if (Turn.state === Turn.STATES.CAPTURING) Turn.reset();
      }
      if (externalNativeId === id) externalNativeId = null;
    }
    if (graph === captureGraph) {
      micInputPolicyLease += 1;
      applyMicMode();
      void reconcileMicInputPolicy();
    }
    noteStopsAnswered();
    if (graph === captureGraph && standbyPreparationPending) prepareStandbyWhenQuiet(true);
  }
}

// A press released this soon, or a tap refused before it was admitted, never held anything said.
function briefPress(row) {
  if (!Number.isFinite(row?.pressUs)) return false;
  if (Number.isFinite(row.releaseUs)) return row.releaseUs - row.pressUs < NO_SOUND_BRIEF_PRESS_MS * 1000;
  return row.mode === "tap" && !row.policyAdmitted;
}

// A press refused while still held is told only once it has lasted longer than a tap.
function tellCaptureFailure(row, ownsTurn) {
  pendingCaptureFailure?.abort();
  const held = Number.isFinite(row?.pressUs) && !Number.isFinite(row.releaseUs) && row.mode !== "tap";
  if (!held) {
    if (!briefPress(row)) {
      // Let go before the microphone was there: said where the person looks for it.
      if (row?.unheard) window.Companion?.setMicrophoneNotice?.("not-ready");
      else showAudioTurnCaptureFailedNotice();
      if (ownsTurn) Turn.captureFailed();
    } else if (ownsTurn && Turn.state === Turn.STATES.CAPTURING) Turn.reset();
    return;
  }
  if (ownsTurn && Turn.state === Turn.STATES.CAPTURING) Turn.reset();
  const failTurn = ownsTurn ? Turn.reserveCaptureFailure() : null;
  const owner = row.owner ?? conversationOwnershipToken;
  const contact = new AbortController();
  pendingCaptureFailure = contact;
  const timer = setTimeout(() => {
    contact.abort();
    if (owner !== conversationOwnershipToken || failTurn?.() === false) return;
    showAudioTurnCaptureFailedNotice();
  }, Math.max(0, (row.pressUs - captureClockUs()) / 1000 + NO_SOUND_BRIEF_PRESS_MS));
  contact.signal.addEventListener("abort", () => clearTimeout(timer));
  // On the document, not the halo: the halo's listeners belong to the one dock mounted.
  const end = () => contact.abort();
  const options = {signal: contact.signal};
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
    document.addEventListener(type, end, options);
  }
  document.addEventListener("keyup", (event) => {
    if (event.key === "Enter" || event.key === " ") end();
  }, options);
  document.addEventListener("focusout", (event) => {
    if (event.target instanceof Node && $("mic")?.contains(event.target)) end();
  }, options);
  window.addEventListener("pagehide", end, options);
}

function applyCaptureEffect(effect) {
  if (effect.type === "turn-check-finished") {
    const {provenance, durationMs} = effect;
    const outcome = {model: "success", legacy: "success", timeout: "timeout", offline: "offline",
      abort: "deactivated", circuit_open: "fallback"}[provenance] ?? "error";
    telemetry.enqueue({name: "voice_turn_check", outcome, provenance, duration_ms: durationMs});
    return;
  }
  const {id, session, type} = effect;
  if (type === "stream-publishing") {
    registerInFlightStreamUpload(id, session, effect.owner);
    return;
  }
  if (["accepted", "rejected", "omitted", "publication-failed", "publication-manual", "stream-upload-ended"].includes(type)) {
    resolveInFlightStreamUpload(id);
    if (type === "stream-upload-ended") return;
  }
  if (type === "completed-end" && !effect.stream && !effect.posted) {
    resolveInFlightStreamUpload(id);
  }
  if (type === "diagnostic" && effect.name === "capture.successor_after_publish") return;
  if (["draft", "overlap", "not-recorded", "refused", "discarded"].includes(type)) {
    const released = isReleasedDraft(effect);
    for (const turnId of effect.ids ?? [id]) {
      // Released, it is still being sent: the outbox delivers it, and its bubble says so until then.
      if (released) {
        const existingWaiting = waitingAudioTurnBubbles.get(turnId);
        const outboxEntry = audioTurnOutbox.get(turnId);
        if (existingWaiting) {
          if (session) existingWaiting.sessionId = session;
        } else if (outboxEntry?.pendingBubble?.isConnected) {
          waitingAudioTurnBubbles.set(turnId, {
            bubble: outboxEntry.pendingBubble,
            owner: outboxEntry.ownershipToken ?? conversationOwnershipToken,
            sessionId: session ?? outboxEntry.sessionId ?? openSessionId,
            pendingSince: outboxEntry.pendingSince ?? performance.now(),
          });
        } else if (session && (session === openSessionId || openSessionId === null)) {
          const bubble = addMessage("user", I18n.t("voiceMessageSending"), null, null, null, { scroll: true });
          setVoiceStatus(bubble, "voiceMessageSending");
          bubble.dataset.voicePending = "true";
          bubble.dataset.clientTurnId = turnId;
          waitingAudioTurnBubbles.set(turnId, {
            bubble,
            owner: conversationOwnershipToken,
            sessionId: session,
            pendingSince: performance.now(),
          });
        }
        if (turnId === sendingNativeTurn && Turn.state === Turn.STATES.SENDING) Turn.reset();
        if (outboxEntry?.ledger) {
          discardAudioTurn(turnId, {
            persist: false,
            preservePendingBubble: waitingAudioTurnBubbles.get(turnId)?.bubble === outboxEntry.pendingBubble,
          });
        }
        continue;
      }
      waitingAudioTurnBubbles.get(turnId)?.bubble.remove();
      waitingAudioTurnBubbles.delete(turnId);
      const entry = audioTurnOutbox.get(turnId);
      // Kept before it ever went out: the wait the turn state showed ends in the same failure.
      if (!entry && type === "draft" && turnId === sendingNativeTurn && Turn.state === Turn.STATES.SENDING) {
        Turn.report(Turn.STATES.FAILED, "not_delivered");
      }
      if (!entry?.ledger) continue;
      discardAudioTurn(turnId, {persist: false});
      if (type === "draft" && entry.sessionId === openSessionId && !nativeGesture) {
        Turn.send();
        Turn.report(Turn.STATES.FAILED, "not_delivered");
      }
    }
  }
  if (type === "memory-only-publication") {
    if (session === openSessionId && !chat.querySelector("[data-voice-memory-only]")) {
      const note = addMessage("user", I18n.t("voiceCaptureMemoryOnly"), null);
      note.dataset.voiceMemoryOnly = "true";
      note.setAttribute("role", "status");
    }
  } else if (type === "not-recorded" && effect.reason === "no_sound") {
    if (!(Number.isFinite(effect.heldUs) && effect.heldUs < NO_SOUND_BRIEF_PRESS_MS * 1000)) showAudioTurnNoSoundNotice();
    if (sendingNativeTurn === id && Turn.state === Turn.STATES.SENDING) Turn.reset();
  } else if (type === "not-recorded" || type === "refused") {
    telemetry.enqueue({name: "audio_turn_undelivered", outcome: "not_recorded"});
    tellCaptureFailure(nativeRows.get(id), nativeGesture === id || (!nativeGesture && !captureActive && !bufferedTurnMode));
    if (sendingNativeTurn === id && Turn.state === Turn.STATES.SENDING) Turn.reset();
  } else if (type === "publication-storage-unavailable" || type === "join-conflict") {
    // It cannot be saved on this device, and is kept in memory and sent all the same.
    warnAudioTurnStorage(new Error(type));
  } else if (type === "publication-manual") {
    discardAudioTurn(id, {persist: false});
    rememberUnsentAudioTurnDraft({turn_id: id, session_id: session, ownership_token: effect.owner,
      createdAt: effect.createdAt, nativePublication: true});
  } else if (["publication-ready", "publication-restored", "completed-end"].includes(type)) {
    const prepared = type === "publication-ready";
    const restored = type === "publication-restored";
    if (effect.captureMode === "hands_free") handsFreeTurns.add(id);
    // Published now: adopt the waiting bubble in place so the indicator never blinks.
    const priorWaiting = waitingAudioTurnBubbles.get(id);
    waitingAudioTurnBubbles.delete(id);
    const sameScreen = !session || session === openSessionId
      || (openSessionId === null && (effect.owner ?? nativeRows.get(id)?.owner) === conversationOwnershipToken);
    const adoptedBubble = !audioTurnOutbox.has(id)
      && priorWaiting?.bubble?.isConnected
      && sameScreen
      ? priorWaiting.bubble
      : null;
    if (!adoptedBubble) priorWaiting?.bubble?.remove();
    if (!audioTurnOutbox.has(id)) {
      audioTurnOutbox.set(id, {
        ledger: true, turnId: id, messages: [], ownershipToken: effect.owner ?? nativeRows.get(id)?.owner,
        sessionId: session, viewGeneration: conversationViewGeneration,
        pendingBubble: adoptedBubble, deliveryTimer: null, ackTimer: null, resolutionTimer: null,
        ackChannel: null, undelivered: effect.failed === true,
        manualReplay: effect.manualReplay === true,
        createdAt: effect.createdAt ?? Date.now(), createdOrder: performance.timeOrigin + performance.now(),
        pendingSince: priorWaiting?.pendingSince ?? pendingSinceFromWall(effect.firstRenderWallMs),
        pendingSinceWallMs: effect.firstRenderWallMs ?? null,
      });
      if (prepared && sameScreen && !hangUpInProgress()) {
        holdPendingAudioTurn(id, channel?.readyState !== "open", {persist: false});
      }
      if (restored && (!openSessionId || session === openSessionId)) {
        ensurePendingAudioTurnBubble(audioTurnOutbox.get(id));
      }
    }
    if (type === "completed-end") {
      const entry = audioTurnOutbox.get(id);
      clearTimeout(entry.deliveryTimer);
      entry.deliveryTimer = null;
      if (sameScreen) ensurePendingAudioTurnBubble(entry);
      if (!effect.posted) armAudioTurnAckDeadline(id, effect.lease);
    }
  } else if (type === "accepted") {
    settleDurablyAcceptedAudioTurn(id, session);
  } else if (type === "rejected") {
    settleRejectedAudioTurn(id, effect.reason, effect.quiet === true);
  }
  if (["publication-restored", "publication-manual", "publication-failed", "accepted", "rejected", "omitted"].includes(type)) renderKeptPublications();
}

function armExternalNativeGesture(atUs = captureClockUs(), replayed = false) {
  if (externalNativeId || nativeGesture || hangUpInProgress()) return false;
  const id = newAudioTurnId();
  externalNativeId = id;
  captureGraph.ledger.input({type: "arm", id, mode: "manual", pressUs: atUs, deliveredUs: captureClockUs(),
    ...(replayed ? {replayed: true} : {})});
  if (nativeRows.has(id) || captureGraph.ledger.holdsColdPress(id)) return true;
  externalNativeId = null;
  return false;
}

function startExternalNativeGesture(event, options) {
  if (!externalNativeId && !armExternalNativeGesture(voiceEventPressUs(event))) {
    event.preventDefault();
    return false;
  }
  const row = nativeRows.get(externalNativeId);
  if (row?.promoted || (!row && !captureGraph.ledger.canPromoteColdPress(externalNativeId))) return false;
  captureGraph.ledger.input({
    type: "promote",
    id: externalNativeId,
    mode: event.detail.mode,
    ...(event.detail.latched === true ? {latched: true} : {}),
  }, options);
  return true;
}

function finishExternalNativeGesture(event) {
  const id = externalNativeId;
  if (!id) return;
  externalNativeId = null;
  if (event.detail?.lifecycle) retireNativeCapture({atUs: (performance.timeOrigin + event.timeStamp) * 1000});
  else {
    // A release replayed into a rebuilt graph keeps the time the owner let go.
    const occurredUs = captureGraph.kind === "worklet"
      ? (performance.timeOrigin + event.timeStamp) * 1000 : captureClockUs();
    const atUs = Number.isFinite(event.detail?.atUs) ? event.detail.atUs : occurredUs;
    const type = event.detail?.cancelled ? "cancel" : event.detail?.draft ? "draft" : "release";
    captureGraph.ledger.input({type, id, atUs});
  }
}

onVoiceIntakeAccepted = (turnId) => captureRuntime?.intake(openSessionId, turnId);
window.Cues?.waitForSound?.();
initializeCaptureRuntime();
prelaunchAudioService();
// The rebuild dock holds the controls until the first graph's dock replaces it, so a first
// graph that cannot be built still leaves one.
mountRebuildDock();
resumeAudioCaptureGraph();

let arrivalPending = false;
let routePending = true;

function openCheckIn(jobId) {
  pendingCheckInJobId = jobId;
  if (jobId && (isActiveChannel() || pc?.connectionState === "connected")) {
    const hash = location.hash;
    const current = workspaceReadGuard();
    routePending = true;
    void previewDuringCall(jobId, channelLabel("check_in"),
      () => current() && pendingCheckInJobId === jobId && location.hash === hash, shown => {
        if (location.hash !== hash) return;
        if (shown) reportOpened(jobId);
        routePending = false;
        history.replaceState(history.state, "", location.href.split("#")[0]);
      }).then(acted => {
        if (acted && pendingCheckInJobId === jobId) pendingCheckInJobId = null;
      });
    return;
  }
  setWorkspaceVisible(true, false);
  MemorySurface.select("outreach", { focus: false });
}

function routeHash() {
  routePending = !canReadWorkspace();
  if (routePending) return;
  const named = /^#session\/(.+)$/.exec(location.hash);
  if (named) {
    const sessionId = named[1];
    if (sessionId === openSessionId && (peerConnectionId || pc || connectionAttempt)) {
      setHistoryVisible(false);
      setWorkspaceVisible(false);
      scrollTranscriptToLatest();
    } else {
      document.dispatchEvent(new CustomEvent("therapy:session-open", { detail: { sessionId } }));
    }
    return;
  }
  const [hash, query] = location.hash.split("?");
  if (hash !== "#check-ins" && hash !== "#model") return;
  if (hash === "#model") {
    pendingCheckInJobId = null;
    setWorkspaceVisible(true, false);
    MemorySurface.select("memories", { focus: false });
  } else {
    pendingModelJobId = null;
    const params = new URLSearchParams(query);
    openCheckIn(params.get("job"));
    if (routePending) return;
    if (params.get("test") === "confirmed") confirmPushTest();
  }
  history.replaceState(history.state, "", location.href.split("#")[0]);
}

function resumeRoutes() {
  if (!canReadWorkspace()) return;
  if (arrivalPending) {
    arrivalPending = false;
    void refreshConnectLabel({ autoResume: true });
  }
  const before = latestWorkspaceLoad;
  if (routePending) routeHash();
  if (!routePending && latestWorkspaceLoad === before && !workspace.hidden && !workspaceLoaded) void loadWorkspace();
}

window.addEventListener("hashchange", routeHash);
document.addEventListener("therapy:uncovered", resumeRoutes);
if (window.TherapyAccountGate && lastAccountId === undefined) arrivalPending = true;
else void refreshConnectLabel({ autoResume: true });
resumeRoutes();

// AC-1: resolve the static TURN config at boot, not inside the budgeted connect
// segment, so co-loaded warm pipelines can't inflate create -> negotiate.
prewarmIceServers();
