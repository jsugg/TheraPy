const VOICE_CLIENT_CAPABILITIES = Object.freeze(["durable_voice_acceptance_v1", "ordered_reply_receipts_v1"]);

// Durable display receipts refer to the same transcript generation as the
// committed answer. Receipt tracking must work even with storage disabled.
let activeTranscriptGeneration = null;
let durableTranscript = null;
let authoritativeTranscript = null;
const pendingAssistantAttachments = new Map();

// Stored messages on screen by identity, kept current from the transcript's own
// mutations, so a merge looks a turn up instead of walking every message.
const messagesByTurn = new Map();
const keyOfMessage = new WeakMap();
let messageIndexObserver = null;

// A voice message merged from several recordings is found by each of their turns.
function refreshIndexedMessage(element) {
  for (const previous of keyOfMessage.get(element) || []) {
    const held = messagesByTurn.get(previous);
    held?.delete(element);
    if (held?.size === 0) messagesByTurn.delete(previous);
  }
  keyOfMessage.delete(element);
  if (element.parentNode !== chat || !element.classList.contains("msg")) return;
  const { sessionId, turnId, mergedTurnIds } = element.dataset;
  if (sessionId === undefined || turnId === undefined) return;
  const keys = [...new Set([turnId, ...(mergedTurnIds || "").split(" ").filter(Boolean)])]
    .map((id) => `${sessionId}\n${id}`);
  for (const key of keys) {
    if (!messagesByTurn.has(key)) messagesByTurn.set(key, new Set());
    messagesByTurn.get(key).add(element);
  }
  keyOfMessage.set(element, keys);
}

function applyMessageMutations(records) {
  for (const record of records) {
    if (record.type === "attributes") {
      if (record.target instanceof Element) refreshIndexedMessage(record.target);
      continue;
    }
    if (record.target !== chat) continue;
    for (const node of record.removedNodes) if (node instanceof Element) refreshIndexedMessage(node);
    for (const node of record.addedNodes) if (node instanceof Element) refreshIndexedMessage(node);
  }
}

function messageForTurn(sessionId, turnId) {
  if (!messageIndexObserver) {
    messageIndexObserver = new MutationObserver(applyMessageMutations);
    messageIndexObserver.observe(chat, {
      childList: true, subtree: true, attributes: true,
      attributeFilter: ["data-turn-id", "data-session-id", "data-merged-turn-ids"],
    });
    for (const element of chat.children) refreshIndexedMessage(element);
  }
  applyMessageMutations(messageIndexObserver.takeRecords());
  const held = messagesByTurn.get(`${sessionId}\n${turnId}`);
  return held ? held.values().next().value : null;
}

// Where this page's last read of a conversation ended, the rows it returned that are
// not on screen yet, and the utterances it last saw in progress. The cursor moves when
// a read arrives, whatever its caller then draws, so a per-turn read asks the server
// for what changed since and, by name, for everything that may still change.
let conversationReads = null;
// Replies whose words arrived ahead of a voice still being made, by turn id: an old
// row gains its audio without a new row, so only a read that names it can see the
// change. A reply can stay voiceless for good (a call cut short), so one is awaited for
// the recovery horizon from its words at most.
const repliesAwaitingVoice = new Map();
const REPLY_VOICE_HORIZON_MS = 120000;
// Try again rows a read names, newest first: one a later read can retire.
const NAMED_RETRY_REPLIES_MAX = 16;

function noteReplyVoice(turn) {
  if (turn?.role !== "assistant" || !Number.isSafeInteger(turn.id) || typeof turn.session_id !== "string") return;
  if (turn.has_audio) repliesAwaitingVoice.delete(turn.id);
  else if (turn.audio_pending === true && !repliesAwaitingVoice.has(turn.id)) {
    repliesAwaitingVoice.set(turn.id, { sessionId: turn.session_id, since: Date.now() });
  }
}

function noteConversationRead(sessionId, detail) {
  if (!detail?.delta || conversationReads?.sessionId !== sessionId) {
    conversationReads = { sessionId, cursor: null, undrawn: new Set(), inProgress: new Set() };
  }
  conversationReads.cursor = typeof detail?.cursor === "string" ? detail.cursor : null;
  for (const turn of detail?.turns || []) {
    if (Number.isSafeInteger(turn?.id)) conversationReads.undrawn.add(turn.id);
    if (turn?.has_audio) repliesAwaitingVoice.delete(turn.id);
  }
  for (const intake of detail?.voice_intakes || []) {
    if (intake?.status === "processing" && typeof intake.turn_id === "string") {
      conversationReads.inProgress.add(intake.turn_id);
    }
  }
}

function forgetConversationReads() {
  conversationReads = null;
}

async function readConversationChanges(sessionId, { turns = [], intakes = [], ...init } = {}) {
  const generation = activeTranscriptGeneration;
  const view = conversationViewGeneration;
  const reads = conversationReads?.sessionId === sessionId ? conversationReads : null;
  const query = new URLSearchParams();
  const unsettled = [];
  if (reads?.cursor) {
    for (const id of reads.undrawn) {
      if (messageForTurn(sessionId, id)) reads.undrawn.delete(id);
    }
    query.set("after", reads.cursor);
    const turnIds = turns.filter((id) => /^\d+$/.test(String(id))).map(Number);
    for (const [id, awaited] of repliesAwaitingVoice) {
      if (awaited.sessionId !== sessionId) continue;
      if (messageForTurn(sessionId, id)?.dataset.audioUrl
          || Date.now() - awaited.since > REPLY_VOICE_HORIZON_MS) repliesAwaitingVoice.delete(id);
      else unsettled.push(id);
    }
    // A failed reply's Try again goes once its question is answered another way.
    const retries = [...chat.querySelectorAll("[data-retry-reply]")].slice(-NAMED_RETRY_REPLIES_MAX);
    for (const button of retries) unsettled.push(Number(button.dataset.retryReply));
    for (const id of new Set([...reads.undrawn, ...unsettled, ...turnIds])) query.append("turn", String(id));
    for (const id of new Set([...reads.inProgress, ...intakes])) query.append("intake", id);
  }
  const path = `/api/sessions/${encodeURIComponent(sessionId)}`;
  const detail = await api(reads?.cursor ? `${path}?${query}` : path, init);
  if (openSessionId === sessionId && activeTranscriptGeneration && detail.owner_generation
      && detail.owner_generation !== activeTranscriptGeneration) {
    // A restore can reuse turn IDs. Only a full read from the current view may replace its rows.
    if (detail.delta || view !== conversationViewGeneration || generation !== activeTranscriptGeneration) {
      throw new DOMException("Transcript read superseded", "AbortError");
    }
    repliesAwaitingVoice.clear();
    replaceAuthoritativeTranscript(sessionId, detail.turns, detail.owner_generation,
      detail.session?.persona, detail.voice_intakes || [], detail.publication_watermark);
  }
  noteConversationRead(sessionId, detail);
  if (openSessionId === sessionId) {
    if (unsettled.length) settleDrawnRows(detail.turns, new Set(unsettled));
    // Outcomes of utterances this read named on its own account, which its caller
    // may not apply; those the caller named are the caller's to apply.
    const ownNames = reads ? [...reads.inProgress].filter((id) => !intakes.includes(id)) : [];
    const outcomes = (detail.voice_intakes || []).filter(
      (intake) => ownNames.includes(intake?.turn_id) && intake.status !== "processing",
    );
    if (outcomes.length) reconcileDurableVoiceIntakeHistory(outcomes);
  }
  return detail;
}

// Rows named because they may have changed on screen are settled here, whatever the
// caller keeps of the read: their voice arrived, or their Try again was answered.
function settleDrawnRows(turns, named) {
  for (const turn of turns || []) {
    if (!named.has(turn?.id)) continue;
    const drawn = messageForTurn(turn.session_id, turn.id);
    if (drawn) settleDrawnRow(drawn, turn);
  }
}

// A stored row brings what a live bubble for it lacked: its place, its voice, and
// whether its Try again still stands.
function settleDrawnRow(drawn, turn) {
  if (Number.isSafeInteger(turn.presentation_seq) && drawn.dataset.presentationSeq === undefined) {
    drawn.dataset.presentationSeq = String(turn.presentation_seq);
  }
  if (turn.role === "assistant" && !Number.isSafeInteger(turn.retry_user_turn_id)) {
    drawn.querySelector("[data-retry-reply]")?.remove();
  }
  upgradePersistedMessage(turn.role, turn.text, turn);
}

// A voice turn's progress: its words, and the dots that stand in for them while Debug notices are off.
function setVoiceStatus(element, key) {
  const text = document.createElement("span");
  text.className = "voice-status-text";
  text.textContent = I18n.t(key);
  const dots = document.createElement("span");
  dots.className = "voice-status-dots";
  dots.setAttribute("aria-hidden", "true");
  dots.append(document.createElement("span"), document.createElement("span"), document.createElement("span"));
  element.replaceChildren(text, dots);
  element.dataset.voiceStatus = key;
}

function savedTranscript(sessionId) {
  return durableTranscript?.sessionId === sessionId ? durableTranscript : null;
}

function persistTranscript(state) {
  durableTranscript = state;
  return true;
}

function transcriptEventInSnapshot(message) {
  const snapshot = authoritativeTranscript;
  if (!snapshot || message.role !== "assistant"
      || message.owner_generation !== snapshot.generation
      || message.session_id !== snapshot.sessionId
      || !Number.isSafeInteger(message.id) || message.id > snapshot.publicationWatermark) return false;
  // Commit order establishes the cut. Identity and attachment contents prove
  // that this particular event was represented in the adopted rows.
  return snapshot.rows.some(row => row.id === message.id && row.role === message.role
    && row.text === message.text && row.language === message.language
    && (message.safety_action !== true || row.safety_action === true)
    && (message.type !== "transcript_audio" || (row.has_audio && row.peaks === message.peaks))
    && (!message.peaks || row.peaks === message.peaks)
    && (!Number.isSafeInteger(message.audio_duration_ms)
      || row.audio_duration_ms === message.audio_duration_ms));
}

function persistTranscriptEvent(message) {
  if (!message.owner_generation) return true; // legacy server
  if (!message.session_id || !Number.isSafeInteger(message.id)) return false;
  const current = savedTranscript(message.session_id);
  const rows = current?.generation === message.owner_generation ? [...current.rows] : [];
  const index = rows.findIndex((row) => row.id === message.id);
  // Attachments may arrive before a duplicate text event. Preserve attachment
  // data across replay of words for the same durable answer.
  const { display_token: _receipt, ...row } = message;
  if (index < 0) rows.push(row);
  else {
    const preservedPeaks = !row.peaks && rows[index].peaks ? { peaks: rows[index].peaks } : {};
    rows[index] = {
      ...rows[index],
      ...row,
      ...preservedPeaks,
      has_audio: row.has_audio || rows[index].has_audio,
    };
  }
  return persistTranscript({
    sessionId: message.session_id, generation: message.owner_generation, rows,
    publicationWatermark: current?.generation === message.owner_generation
      ? current.publicationWatermark : 0,
  });
}

function applyDurableAssistantEvent(message, channel) {
  const { owner_generation: generation, session_id: sessionId, id } = message;
  const key = JSON.stringify([generation, sessionId, id]);
  const current = savedTranscript(sessionId);
  const textRow = current?.generation === generation
    ? current.rows.find(row => row.id === id && row.role === "assistant") : null;
  const attachment = message.type === "transcript_audio";
  if (attachment && !textRow) {
    pendingAssistantAttachments.set(key, message);
    return;
  }
  if (textRow && textRow.text !== message.text) return;

  const pending = !attachment && pendingAssistantAttachments.get(key);
  const merged = pending?.text === message.text
    ? { ...message, has_audio: pending.has_audio, peaks: pending.peaks ?? message.peaks,
      audio_duration_ms: pending.audio_duration_ms ?? message.audio_duration_ms } : message;
  if (!persistTranscriptEvent(merged)) return;
  pendingAssistantAttachments.delete(key);

  if (!transcriptEventInSnapshot(merged) && !upgradePersistedMessage(merged.role, merged.text, merged)) {
    addMessage(merged.role, merged.text, merged.language, merged);
  }
  if (typeof noteDurableAssistantTurn === "function") {
    noteDurableAssistantTurn(merged, attachment);
  }
  if (attachment) return;
  if (sessionId === openSessionId && typeof message.display_token === "string"
      && channel.readyState === "open") {
    channel.send(JSON.stringify({
      type: "reply_displayed", session_id: sessionId, answer_id: id,
      display_token: message.display_token, owner_generation: generation,
    }));
  }
  Turn.complete();
}

function acceptsTranscriptEvent(message) {
  return (!activeTranscriptGeneration || message.owner_generation === activeTranscriptGeneration)
    && (!message.session_id || !openSessionId || message.session_id === openSessionId);
}

function isIdentityFreeTypedRow(row) {
  return Boolean(
    row && row.role === "user" && row.modality === "text"
    && !(typeof row.client_turn_id === "string" && row.client_turn_id),
  );
}

function replaceAuthoritativeTranscript(sessionId, rows, generation, persona, intakes, watermark = 0) {
  const sameSession = sessionId === openSessionId;
  const place = sameSession ? readingPlace() : null;
  const unacknowledgedEchoes = sameSession
    ? [...chat.querySelectorAll(".msg[data-awaiting-echo], .msg[data-echo-timed-out]")]
    : [];
  const priorLegacyTextCounts = new Map();
  if (sameSession) {
    for (const el of chat.querySelectorAll(
      ".msg.user[data-typed-turn]:not([data-awaiting-echo]):not([data-echo-timed-out]):not([data-queued])",
    )) {
      if (el.dataset.clientTurnId) continue;
      const t = el.textContent || "";
      priorLegacyTextCounts.set(t, (priorLegacyTextCounts.get(t) || 0) + 1);
    }
  }
  setOpenSession(sessionId);
  activeTranscriptGeneration = generation;
  pendingAssistantAttachments.clear();
  const snapshot = { sessionId, generation, rows,
    publicationWatermark: Number.isSafeInteger(watermark) ? watermark : 0 };
  authoritativeTranscript = persistTranscript(snapshot) ? snapshot : null;
  historyLoaded = true;
  clearTranscriptSkeleton();
  renderedLanguage = "";
  if (typeof clearTransientLiveSpeaking === "function") clearTransientLiveSpeaking();
  chat.replaceChildren();
  for (const row of rows) addMessage(row.role, row.text, row.language, row, persona);
  if (unacknowledgedEchoes.length) {
    const landedClientIds = new Set();
    const newLegacyTextCounts = new Map();
    for (const row of rows) {
      if (row.role === "user" && row.modality === "text") {
        if (typeof row.client_turn_id === "string" && row.client_turn_id) {
          landedClientIds.add(row.client_turn_id);
        } else {
          const t = row.text || "";
          newLegacyTextCounts.set(t, (newLegacyTextCounts.get(t) || 0) + 1);
        }
      }
    }
    const newlyLandedByText = new Map();
    for (const [t, count] of newLegacyTextCounts.entries()) {
      const delta = count - (priorLegacyTextCounts.get(t) || 0);
      if (delta > 0) newlyLandedByText.set(t, delta);
    }
    for (const element of unacknowledgedEchoes) {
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
        if (typeof pendingTypedEchoes !== "undefined") {
          const pIdx = pendingTypedEchoes.findIndex((p) => p.element === element);
          if (pIdx >= 0) {
            clearTimeout(pendingTypedEchoes[pIdx].timer);
            pendingTypedEchoes.splice(pIdx, 1);
          }
        }
      } else {
        chat.appendChild(element);
      }
    }
  }
  drawQueuedMessagesForOpenSession();
  for (const entry of audioTurnOutbox.values()) ensurePendingAudioTurnBubble(entry);
  if (typeof waitingAudioTurnBubbles !== "undefined") {
    const stored = new Set(rows.map((row) => row.client_turn_id));
    for (const [turnId, { bubble, owner }] of waitingAudioTurnBubbles) {
      if (owner === conversationOwnershipToken && !stored.has(turnId)) chat.append(bubble);
    }
  }
  ensureUnsentAudioTurnDraftBubbles();
  ensureAudioTurnAdmissionNotice();
  reconcileDurableVoiceIntakeHistory(intakes);
  returnToReadingPlace(place);
}

async function transcriptForOffer(answer) {
  const sessionId = answer.session_id;
  const generation = answer.owner_generation || null;
  if (!sessionId || !generation) return null;
  const saved = savedTranscript(sessionId);
  if (!saved && openSessionId !== sessionId && !answer.resumed && !answer.turns?.length) return null;
  let detail;
  try {
    detail = await api(`/api/sessions/${encodeURIComponent(sessionId)}`);
  } catch (error) {
    // Not stored until its first turn lands: the offer's empty transcript is all of it.
    if (error.status === 404 && !(answer.turns || []).length) return null;
    throw error;
  }
  if (detail.owner_generation !== generation) throw new Error("Transcript changed during reconnect");
  return detail;
}

const durableVoiceNotices = new Map();
const durableVoiceStatusReads = new Set();

let onVoiceIntakeAccepted = null;

const voiceIntakeRevisionByTurn = new Map(); // Survives removal or rebuilding of the bubble.

// A question the server could not answer, asked again by the page: its turn id -> { tries, told }.
const replyRecoveries = new Map();

// The newest question is asked again without a word, and the row that says it could not be
// answered shows itself once that has failed enough. Older ones are left as they stand.
function askReplyAgain(div, retry, questionId) {
  const newest = [...chat.querySelectorAll(".msg.user[data-turn-id]")].at(-1);
  if (Number(newest?.dataset.turnId) !== questionId || !retry.isConnected) return;
  const recovery = replyRecoveries.get(questionId)
    ?? { tries: Reconnect.patience(Reconnect.MESSAGE_DELAYS_MS, Reconnect.TOLD_DELAYS_MS) };
  replyRecoveries.set(questionId, recovery);
  div.hidden = !recovery.told;
  const again = () => {
    const told = recovery.tries.failed(() => {
      if (!retry.isConnected) return;
      retry.click();
      again();
    });
    if (!told) return;
    recovery.told = true;
    div.hidden = false;
  };
  again();
}

function appendReplyRetry(div, role, turn) {
  if (role === "assistant" && Number.isSafeInteger(turn?.retry_user_turn_id)
      && Number.isSafeInteger(turn.id) && typeof turn.session_id === "string") {
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "voice-unsent-send";
    retry.dataset.retryReply = String(turn.id);
    retry.textContent = I18n.t("tryAgainNow");
    retry.addEventListener("click", () => {
      if (openSessionId !== turn.session_id || channel?.readyState !== "open") return;
      channel.send(JSON.stringify({
        type: "retry_reply", user_turn_id: turn.retry_user_turn_id, failed_turn_id: turn.id,
      }));
    });
    div.appendChild(retry);
    // Once the rows drawn with it are in place.
    queueMicrotask(() => askReplyAgain(div, retry, turn.retry_user_turn_id));
  }
}

function clearVoiceRetryAttempt(turnId) {
  const pending = pendingDurableAudioTurns.get(turnId);
  if (pending) {
    clearTimeout(pending.statusTimer);
    pending.bubble?.remove();
    pendingDurableAudioTurns.delete(turnId);
  }
}

function observeVoiceIntakeRevision(intake) {
  const { turn_id: turnId, session_id: sessionId, revision } = intake || {};
  if (typeof turnId !== "string" || !turnId || (sessionId && openSessionId && sessionId !== openSessionId)) {
    return false;
  }
  const previous = voiceIntakeRevisionByTurn.get(turnId);
  if (!Number.isSafeInteger(revision) || revision < 1) return previous === undefined;
  if (previous !== undefined && previous > revision) return false;
  voiceIntakeRevisionByTurn.set(turnId, revision);
  return true;
}

function removeVoiceRecovery(turnId) {
  chat.querySelector(`[data-voice-recovery="${CSS.escape(turnId)}"]`)?.remove();
}

// What the server could not do with a recording it still holds, and how often this page has
// asked it again by itself: turn id -> { tries, revision, view }.
const voiceRecoveries = new Map();

function endVoiceRecovery(turnId) {
  voiceRecoveries.get(turnId)?.tries.stop();
  voiceRecoveries.delete(turnId);
}

/* The server gave up on processing a recording, or on the audio of its reply, and holds what it
 * needs to do it again. The page asks it to, as the button would: the message keeps its dots, and
 * a written reply stands by itself. The button and its words come once enough of that has failed. */
function showVoiceRecovery(intake) {
  const { turn_id: turnId, session_id: sessionId, status, revision } = intake;
  if (openSessionId !== sessionId || !Number.isSafeInteger(revision)) return;
  const view = conversationViewGeneration;
  const recovery = voiceRecoveries.get(turnId)
    ?? { tries: Reconnect.patience(Reconnect.MESSAGE_DELAYS_MS, Reconnect.TOLD_DELAYS_MS) };
  if (recovery.view === view && recovery.revision >= revision) return;
  voiceRecoveries.set(turnId, Object.assign(recovery, { revision, view }));
  const selector = `[data-voice-recovery="${CSS.escape(turnId)}"]`;
  const place = document.createComment("voice recovery");
  (chat.querySelector(selector) ?? pendingDurableAudioTurns.get(turnId)?.bubble
    ?? audioTurnOutbox.get(turnId)?.pendingBubble)?.before(place);
  clearDurableVoiceNotice(turnId);
  if (audioTurnOutbox.has(turnId) || unsentAudioTurnDrafts.has(turnId)) {
    settleAcceptedAudioTurn(turnId, { keepFirstRender: true });
  }
  clearVoiceRetryAttempt(turnId);
  chat.querySelector(selector)?.remove();
  chat.querySelector(`[data-voice-audio-failed="${CSS.escape(turnId)}"]`)?.remove();
  const audioOnly = status === "audio_failed";
  let note = null;
  let needsReconciliation = false;
  const ownsView = () => openSessionId === sessionId && conversationViewGeneration === view
    && voiceRecoveries.get(turnId) === recovery && recovery.revision === revision;
  const ask = async () => {
    if (!ownsView()) return;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), DURABLE_VOICE_STATUS_TIMEOUT_MS);
    try {
      const sessionPath = `/api/sessions/${encodeURIComponent(sessionId)}`;
      if (!needsReconciliation) {
        try {
          await api(`${sessionPath}/voice-retry`, {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ turn_id: turnId, revision }), signal: controller.signal,
          });
        } catch (error) {
          if (error?.status !== 409) throw error;
          needsReconciliation = true;
        }
      }
      if (!ownsView()) return;
      if (needsReconciliation) {
        const detail = await readConversationChanges(sessionId, {
          signal: controller.signal, cache: "no-store", intakes: [turnId],
        });
        if (!ownsView() || !Array.isArray(detail.voice_intakes)) return;
        const inProgress = detail.voice_intakes.some((item) => item?.status === "processing");
        reconcileCanonicalVoiceTurns((detail.turns || []).filter(
          (turn) => !inProgress || turn?.role !== "assistant" || spokenTurnAudio(turn),
        ));
        reconcileDurableVoiceIntakeHistory(detail.voice_intakes);
        const current = detail.voice_intakes.find((item) => item?.turn_id === turnId);
        if (!current) {
          note?.remove();
          endVoiceRecovery(turnId);
        }
        // Only the same authoritative, retryable revision can make another POST safe.
        needsReconciliation = !(current?.revision === revision && current.retryable === true);
        if (ownsView()) again();
        return;
      }
      // A successful retry moves the durable revision forward before its status read.
      observeVoiceIntakeRevision({ turn_id: turnId, session_id: sessionId, revision: revision + 1 });
      if (note) setVoiceStatus(note, "voiceMessageStillProcessing");
      pendingDurableAudioTurns.set(turnId, {
        bubble: note, sessionId, manualRetry: true, pendingSince: firstRenderOf(turnId) ?? performance.now(),
        processingReportedAt: performance.now(), statusTimer: null,
      });
      void refreshDurableVoiceStatus(turnId);
    } catch (_) {
      // A conflicted revision keeps reading on later tries, even if this read failed.
      if (ownsView()) again();
    } finally {
      clearTimeout(timer);
    }
  };
  const tell = () => {
    recovery.told = true;
    place.remove();
    note?.before(place);
    note?.remove();
    note = addMessage(audioOnly ? "assistant" : "user", I18n.t(
      audioOnly ? "voiceAudioRetry" : "voiceRecordingRetry",
    ), null);
    note.dataset.voiceRecovery = turnId;
    note.dataset.voiceRecoveryRevision = String(revision);
    if (place.isConnected) place.replaceWith(note);
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "voice-unsent-send";
    retry.textContent = I18n.t("tryAgainNow");
    retry.addEventListener("click", () => {
      if (retry.disabled || !ownsView() || !note.isConnected) return;
      retry.disabled = true;
      // The owner asked: a new wait, with its own patience.
      recovery.told = false;
      recovery.tries.stop();
      setVoiceStatus(note, "voiceMessageStillProcessing");
      void ask();
    });
    note.appendChild(retry);
  };
  const again = () => {
    if (recovery.tries.failed(() => { void ask(); })) tell();
  };
  if (recovery.told) {
    tell();
    again();
    return;
  }
  if (!audioOnly) {
    note = addMessage("user", I18n.t("voiceMessageStillProcessing"), null);
    setVoiceStatus(note, "voiceMessageStillProcessing");
    note.dataset.voiceRecovery = turnId;
    note.dataset.voiceRecoveryRevision = String(revision);
    note.dataset.voicePending = "true";
    note.dataset.voiceProcessing = "true";
    if (place.isConnected) place.replaceWith(note);
  }
  place.remove();
  again();
}

function reconcileCanonicalVoiceTurns(turns) {
  for (const turn of turns || []) {
    if (
      turn?.role === "user" && turn.id != null
      && typeof turn.client_turn_id === "string" && turn.client_turn_id
      && typeof noteOwedUserRowId === "function"
    ) {
      noteOwedUserRowId(turn.client_turn_id, turn.id);
    }
    // Match already-rendered durable turns by (session_id, id) FIRST across both
    // voice and text turns so an echoed typed turn carrying a webrtc-text:*
    // client_turn_id is settled in place rather than treated as a new recording.
    if (turn?.id != null && turn.session_id) {
      const drawn = messageForTurn(turn.session_id, turn.id);
      if (drawn) {
        settleDrawnRow(drawn, turn);
        if (turn.role === "assistant" && typeof noteDurableAssistantTurn === "function") {
          noteDurableAssistantTurn(turn);
        }
        if (typeof turn.client_turn_id === "string" && turn.client_turn_id) {
          if (!durableVoiceNotices.has(turn.client_turn_id)) {
            forgetAudioTurnFirstRender(turn.client_turn_id);
          }
          const pending = pendingDurableAudioTurns.get(turn.client_turn_id);
          if (pending && !pending.manualRetry) {
            clearTimeout(pending.statusTimer);
            pendingDurableAudioTurns.delete(turn.client_turn_id);
          }
        }
        continue;
      }
    }
    const isVoiceTurn = turn?.modality === "voice" || Boolean(turn?.has_audio);
    const clientTurnId = isVoiceTurn && typeof turn?.client_turn_id === "string"
      ? turn.client_turn_id : null;
    if (clientTurnId) {
      if (!durableVoiceNotices.has(clientTurnId)) forgetAudioTurnFirstRender(clientTurnId);
      const selector = `[data-client-turn-id="${CSS.escape(clientTurnId)}"]`;
      const pending = pendingDurableAudioTurns.get(clientTurnId);
      // Its waiting bubble names no turn: the words take its place.
      const existing = chat.querySelector(selector) || recoveringMessage(clientTurnId)
        || (pending && !pending.manualRetry && pending.bubble?.isConnected ? pending.bubble : null);
      if (!existing?.dataset.turnId) {
        const sentAt = existing ? document.createComment("sent") : null;
        if (sentAt) existing.before(sentAt);
        const before = chat.lastChild;
        const message = addMessage(turn.role, turn.text, turn.language, turn);
        if (existing) {
          existing.remove();
          if (typeof waitingAudioTurnBubbles !== "undefined") {
            const held = waitingAudioTurnBubbles.get(clientTurnId);
            if (held) {
              held.bubble?.remove();
              waitingAudioTurnBubbles.delete(clientTurnId);
            }
          }
          if (typeof placeSettledTranscript === "function") {
            placeSettledTranscript(message, sentAt, turn.presentation_seq);
          } else if (sentAt?.isConnected) {
            // A language divider travels with the message it introduces.
            const appended = [];
            for (let node = before?.nextSibling; node; node = node.nextSibling) appended.push(node);
            sentAt.replaceWith(...appended);
          }
        }
        sentAt?.remove();
      } else if (turn.role === "user") {
        upgradePersistedMessage(turn.role, turn.text, turn);
      }
      if (pending?.manualRetry && existing !== pending.bubble) continue;
      if (pending) {
        clearTimeout(pending.statusTimer);
      }
      pendingDurableAudioTurns.delete(clientTurnId);
      continue;
    }
    // An identity-free replay cannot prove it is new; the live/history merge
    // already rendered it, so appending would duplicate every legacy payload.
    if (turn?.id == null || !turn.session_id) continue;
    // If this canonical typed row matches an unacknowledged local RTC bubble by
    // exact client_turn_id before the live echo arrives, bind it in place.
    if (
      turn.role === "user" && turn.modality === "text"
      && typeof turn.client_turn_id === "string" && turn.client_turn_id
    ) {
      const pendingBubble = chat.querySelector(
        `.msg.user[data-rtc-submission-id="${CSS.escape(turn.client_turn_id)}"]:not([data-turn-id])`,
      );
      if (pendingBubble) {
        if (typeof bindMessageTurn === "function") bindMessageTurn(pendingBubble, turn);
        pendingBubble.removeAttribute("data-awaiting-echo");
        pendingBubble.removeAttribute("data-echo-timed-out");
        pendingBubble.dataset.echoReceived = "true";
        if (typeof languageLabel === "function") {
          const label = languageLabel(turn.language);
          if (label) pendingBubble.dataset.language = label;
        }
        if (typeof pendingTypedEchoes !== "undefined") {
          const pIdx = pendingTypedEchoes.findIndex((p) => p.element === pendingBubble);
          if (pIdx >= 0) {
            clearTimeout(pendingTypedEchoes[pIdx].timer);
            pendingTypedEchoes.splice(pIdx, 1);
          }
        }
        if (typeof placeSettledTranscript === "function") {
          placeSettledTranscript(pendingBubble, null, turn.presentation_seq);
        }
        continue;
      }
    }
    addMessage(turn.role, turn.text, turn.language, turn);
    if (turn.role === "assistant" && typeof noteDurableAssistantTurn === "function") {
      noteDurableAssistantTurn(turn);
    }
  }
}

/* A read that did not find the turn being worked on: it failed, or the server knows
 * nothing of it. Its owner is told once the app gives up, counted from when the server
 * last vouched for it, and never for a connection the banner speaks for. */
function noteDurableVoiceMiss(turnId, pending) {
  pending.misses = (pending.misses ?? 0) + 1;
  const since = Math.max(pending.pendingSince, pending.processingReportedAt ?? -Infinity);
  if (!Reconnect.recovering && Reconnect.gaveUp(pending.readAt - since)) {
    markDurableVoiceRetryable(turnId);
  }
}

/* A live channel brings the reply to a message already in words. While there is none, past the
 * last place for one, the page reads for it until nothing is being worked on. */
function readForReplyWithoutChannel(turnId, sessionId, notice, misses = 0) {
  setTimeout(async () => {
    const owed = () => durableVoiceNotices.get(turnId) === notice && openSessionId === sessionId;
    if (!owed()) return;
    if (channel?.readyState !== "open" && !pendingDurableAudioTurns.has(turnId)) {
      const view = conversationViewGeneration;
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), DURABLE_VOICE_STATUS_TIMEOUT_MS);
      try {
        const detail = await readConversationChanges(sessionId, { signal: controller.signal, intakes: [turnId] });
        if (!owed() || conversationViewGeneration !== view) return;
        const intakes = detail.voice_intakes || [];
        const inProgress = intakes.some((intake) => intake?.status === "processing");
        reconcileCanonicalVoiceTurns((detail.turns || []).filter(
          (turn) => !inProgress || turn?.role !== "assistant" || spokenTurnAudio(turn),
        ));
        reconcileDurableVoiceIntakeHistory(intakes);
        if (!inProgress) return;
        misses = 0;
      } catch (_) {
        misses += 1;
      } finally {
        clearTimeout(timer);
      }
    }
    readForReplyWithoutChannel(turnId, sessionId, notice, misses);
  }, Math.min(DURABLE_VOICE_RECONCILE_MAX_MS, DURABLE_VOICE_RECONCILE_INTERVAL_MS * 2 ** misses));
}

// Back to dots: the turn is being asked after again.
function waitForDurableVoiceAgain(turnId, pending) {
  // Told, and taken back: a whole patience again.
  if (pending.toldAt != null) pending.processingReportedAt = performance.now();
  pending.misses = 0;
  pending.toldAt = null;
  const { bubble } = pending;
  if (!bubble?.isConnected || bubble.dataset.voiceRetryable !== "true") return;
  delete bubble.dataset.voiceRetryable;
  setVoiceStatus(bubble, "voiceMessageStillProcessing");
  bubble.dataset.voiceProcessing = "true";
  bubble.dataset.voicePending = "true";
  scheduleDurableVoiceReconciliation(turnId, pending);
}

function markDurableVoiceRetryable(turnId) {
  const pending = pendingDurableAudioTurns.get(turnId);
  if (!pending || pending.status) return;
  const bubble = pending?.bubble;
  if (!bubble?.isConnected) return;
  pending.toldAt ??= performance.now();
  clearTimeout(pending.statusTimer);
  pending.statusTimer = null;
  // Repainting an unchanged bubble re-announces it and drops focus on its button.
  if (bubble.dataset.voiceRetryable === "true" && bubble.querySelector("button.voice-unsent-send")) {
    scheduleDurableVoiceReconciliation(turnId, pending);
    return;
  }
  bubble.textContent = I18n.t("voiceMessageNotAnswered");
  delete bubble.dataset.voicePending;
  delete bubble.dataset.voiceTranscribing;
  delete bubble.dataset.voiceProcessing;
  bubble.dataset.voiceRetryable = "true";
  const retry = document.createElement("button");
  retry.type = "button";
  retry.className = "voice-unsent-send";
  retry.textContent = I18n.t("tryAgainNow");
  retry.addEventListener("click", () => {
    void refreshDurableVoiceStatus(turnId, { requested: true });
  });
  bubble.appendChild(retry);
  scheduleDurableVoiceReconciliation(turnId, pending);
}

function waitingAudioTurnBubble(turnId) {
  const pending = pendingDurableAudioTurns.get(turnId);
  const waitingEntry = typeof waitingAudioTurnBubbles !== "undefined"
    ? waitingAudioTurnBubbles.get(turnId) : null;
  const waiting = waitingEntry
    && (typeof conversationOwnershipToken === "undefined"
      || waitingEntry.owner === conversationOwnershipToken)
    ? waitingEntry.bubble : null;
  const bubble = (pending?.manualRetry ? null : pending?.bubble)
    || audioTurnOutbox.get(turnId)?.pendingBubble
    || waiting;
  if (bubble?.isConnected) return bubble;
  if (typeof turnId !== "string" || !turnId) return null;
  return chat.querySelector(
    `.msg.user[data-client-turn-id="${CSS.escape(turnId)}"]:not([data-turn-id])`,
  ) ?? recoveringMessage(turnId);
}

// The dots of a message being heard again, for as long as none of its words are here.
function recoveringMessage(turnId) {
  const id = CSS.escape(turnId);
  return chat.querySelector(`.msg.user[data-client-turn-id="${id}"]`) ? null
    : chat.querySelector(`.msg.user[data-voice-recovery="${id}"]`);
}

function settleDurableAudioTranscript(turnId, sessionId) {
  let settled = false;
  if (typeof waitingAudioTurnBubbles !== "undefined") {
    const held = waitingAudioTurnBubbles.get(turnId);
    if (held) {
      held.bubble?.remove();
      waitingAudioTurnBubbles.delete(turnId);
      settled = true;
    }
  }
  const pending = pendingDurableAudioTurns.get(turnId);
  if (!pending) {
    if (!durableVoiceNotices.has(turnId)) forgetAudioTurnFirstRender(turnId);
    return settled;
  }
  if (pending.sessionId && sessionId && pending.sessionId !== sessionId) return settled;
  // Existing words do not settle the new attempt.
  if (pending.manualRetry && !recoveringMessage(turnId)) return settled;
  clearTimeout(pending.statusTimer);
  pending.bubble?.remove();
  pendingDurableAudioTurns.delete(turnId);
  if (!durableVoiceNotices.has(turnId)) forgetAudioTurnFirstRender(turnId);
  return true;
}

// Every utterance's place in its conversation, from every read: a delta read
// carries only some of them, and a bubble is placed against all of them.
const voiceIntakeOrdinals = new Map();

// The first message that was said after this one. A stored one without a place was typed.
function laterThan(intake) {
  return [...chat.querySelectorAll("[data-client-turn-id]")].find((element) => {
    const { clientTurnId, turnId } = element.dataset;
    return (voiceIntakeOrdinals.get(clientTurnId) ?? (turnId ? -Infinity : Infinity)) > Number(intake.ordinal);
  });
}

function reconcileDurableVoiceIntakeHistory(intakes) {
  for (const intake of intakes) {
    if (typeof intake?.turn_id !== "string") continue;
    voiceIntakeOrdinals.set(intake.turn_id, Number(intake.ordinal));
    if (intake.status !== "processing") conversationReads?.inProgress.delete(intake.turn_id);
  }
  for (const intake of intakes) {
    if (!observeVoiceIntakeRevision(intake)) continue;
    const turnId = intake.turn_id;
    // The server's record of a turn is its acknowledgement, whether or not the
    // ack itself arrived: a reload can land between the two. The turn keeps the
    // promise this page made when it first drew it (R33), not one from its history.
    serverHeldAudioTurns.add(turnId);
    onVoiceIntakeAccepted?.(turnId);
    const drawnSince = firstRenderOf(turnId);
    if (audioTurnOutbox.has(turnId) || unsentAudioTurnDrafts.has(turnId)) {
      settleAcceptedAudioTurn(turnId, { keepFirstRender: true });
    }
    const status = intake.status;
    const assistant = Number.isSafeInteger(intake.assistant_turn_id)
      ? chat.querySelector(`.msg.assistant[data-turn-id="${intake.assistant_turn_id}"]`)
      : null;
    if (assistant) markVoiceReplyShown(assistant, [turnId]);
    if (status === "failed" || status === "audio_failed" || status === "unheard") {
      clearDurableVoiceNotice(turnId);
    }
    if (intake.retryable === true && (status === "failed" || status === "audio_failed")) {
      showVoiceRecovery(intake);
      continue;
    }
    const manual = pendingDurableAudioTurns.get(turnId);
    if (manual?.manualRetry) {
      if (status === "processing") {
        manual.processingReportedAt = performance.now();
        scheduleDurableVoiceReconciliation(turnId, manual);
        continue;
      }
      clearVoiceRetryAttempt(turnId);
    }
    removeVoiceRecovery(turnId);
    if (status !== "processing") endVoiceRecovery(turnId);
    // The stored message, or the live one whose words already arrived ahead of
    // its stored id: a snapshot taken before the words must not stand a
    // placeholder beside them.
    const canonical = chat.querySelector(
      `[data-client-turn-id="${CSS.escape(turnId)}"][data-turn-id]`,
    ) || chat.querySelector(
      `.msg.user[data-client-turn-id="${CSS.escape(turnId)}"]`
        + ":not([data-voice-pending]):not([data-voice-unheard])"
        + ":not([data-voice-retryable]):not([data-voice-undelivered])",
    );
    if (status === "audio_failed") {
      forgetAudioTurnFirstRender(turnId);
      const selector = `[data-voice-audio-failed="${CSS.escape(turnId)}"]`;
      if (!chat.querySelector(selector)) {
        const note = addMessage("assistant", I18n.t("voiceReplyAudioFailed"), null);
        note.dataset.voiceAudioFailed = turnId;
      }
      const pending = pendingDurableAudioTurns.get(turnId);
      if (pending) {
        clearTimeout(pending.statusTimer);
        pending.bubble?.remove();
        pendingDurableAudioTurns.delete(turnId);
      }
      continue;
    }
    if (canonical) {
      if (status === "processing") {
        const heldSince = durableVoiceHeldSince(intake.accepted_at, intake.age_ms);
        const pendingSince = Math.min(drawnSince ?? Infinity, heldSince ?? performance.now());
        watchDurableVoiceReply(turnId, intake.session_id, pendingSince);
        drawDurableVoiceNotice(turnId, canonical);
      }
      if (!durableVoiceNotices.has(turnId)) forgetAudioTurnFirstRender(turnId);
      const pending = pendingDurableAudioTurns.get(turnId);
      if (pending) {
        clearTimeout(pending.statusTimer);
        if (pending.bubble !== canonical) pending.bubble?.remove();
        pendingDurableAudioTurns.delete(turnId);
      }
      continue;
    }
    if (status === "completed") {
      settleDurableAudioTranscript(turnId, intake.session_id);
      continue;
    }
    if (status === "unheard" || status === "failed") {
      forgetAudioTurnFirstRender(turnId);
      let pending = pendingDurableAudioTurns.get(turnId);
      // Nothing heard is news only to a page still waiting on that message.
      if (status === "unheard" && !pending?.bubble && drawnSince == null) continue;
      if (!pending || !pending.bubble) {
        const bubble = document.createElement("div");
        bubble.className = "msg user";
        bubble.dataset.voiceUnheard = "true";
        bubble.dataset.clientTurnId = turnId;
        chat.appendChild(bubble);
        pending = pending || {
          bubble: null, sessionId: intake.session_id || null,
          statusTimer: null,
        };
        pending.bubble = bubble;
        pendingDurableAudioTurns.set(turnId, pending);
      }
      if (pending.bubble && !pending.bubble.isConnected) chat.appendChild(pending.bubble);
      if (pending.status !== status) {
        settleDurableAudioOutcome(turnId, intake.session_id, status);
      }
      const later = laterThan(intake);
      if (later && pending.bubble !== later) later.before(pending.bubble);
      continue;
    }
    let pending = pendingDurableAudioTurns.get(turnId);
    if (!pending || !pending.bubble) {
      // One this page still thought it had to deliver: the server took it, its answer got lost.
      const waiting = typeof waitingAudioTurnBubbles !== "undefined" ? waitingAudioTurnBubbles.get(turnId) : null;
      if (waiting) waitingAudioTurnBubbles.delete(turnId);
      const bubble = waiting?.bubble ?? document.createElement("div");
      bubble.className = "msg user";
      bubble.dataset.clientTurnId = turnId;
      bubble.dataset.voicePending = "true";
      bubble.dataset.voiceTranscribing = "true";
      setVoiceStatus(bubble, "voiceMessageTranscribing");
      if (!bubble.isConnected) chat.appendChild(bubble);
      pending = pending || {
        bubble: null, sessionId: intake.session_id || null,
        statusTimer: null, pendingSince: drawnSince ?? waiting?.pendingSince,
      };
      pending.bubble = bubble;
      pendingDurableAudioTurns.set(turnId, pending);
    } else if (pending.bubble && !pending.bubble.isConnected) {
      chat.appendChild(pending.bubble);
    }
    waitForDurableVoiceAgain(turnId, pending);
    scheduleDurableVoiceResolution(
      turnId, pending, intake.accepted_at, intake.age_ms,
    );
    const later = laterThan(intake);
    if (later && pending.bubble !== later) later.before(pending.bubble);
  }
}

async function readLanding(landing, askedOn, viewGeneration) {
  let detail;
  try {
    detail = await readConversationChanges(landing.sessionId, {
      cache: "no-store", turns: landing.assistantTurnIds, intakes: [...landing.clientTurnIds],
    });
  } catch (error) {
    noteLanding(landing, "unreadable");
    console.warn("[landing] could not read the conversation it landed in", error);
    return false;
  }
  if (
    channel !== askedOn || conversationViewGeneration !== viewGeneration
    || openSessionId !== landing.sessionId
  ) {
    noteLanding(landing, "superseded");
    return false;
  }
  const wanted = new Set(landing.assistantTurnIds);
  const turns = (detail.turns || []).filter(
    (turn) => turn?.session_id === landing.sessionId
      && (wanted.has(String(turn.id)) || landing.clientTurnIds.has(turn.client_turn_id)),
  );
  reconcileCanonicalVoiceTurns(turns);
  // Only this landing's completed intakes can clear Retry and advance its watermark.
  reconcileDurableVoiceIntakeHistory((detail.voice_intakes || []).filter(
    (intake) => intake?.status === "completed" && intake.session_id === landing.sessionId
      && landing.clientTurnIds.has(intake.turn_id),
  ));
  return true;
}

async function showLanding(landing, askedOn) {
  landing.receivedAtMs ??= performance.now();
  const viewGeneration = conversationViewGeneration;
  if (landing.sessionId !== openSessionId) {
    noteLanding(landing, "another conversation");
    return;
  }
  const drawn = landingIsDrawn(landing);
  const reading = !drawn || landing.clientTurnIds.size
    ? readLanding(landing, askedOn, viewGeneration) : null;
  if (!drawn && !(await reading)) return;
  // Already-drawn replies can acknowledge without waiting for Retry reconciliation.
  acknowledgeLandingInView(landing, askedOn, viewGeneration, reading);
  if (drawn && reading) await reading;
}

function acknowledgeLandingInView(landing, askedOn, viewGeneration, reading = null) {
  landingsAwaitingView.delete(landing.landingId);
  if (landingAckSuperseded(landing, askedOn, viewGeneration)) return;
  if (!landingIsDrawn(landing)) {
    noteLanding(landing, "not on screen");
    return;
  }
  if (!transcriptInView()) {
    awaitLandingView(landing, askedOn, viewGeneration);
    if (document.visibilityState === "hidden" && typeof acknowledgeHiddenLandingIfAudible === "function") {
      void acknowledgeHiddenLandingIfAudible(landing, askedOn, viewGeneration, reading);
      return;
    }
    noteLanding(
      landing,
      document.visibilityState === "visible" ? "transcript covered" : "out of view",
    );
    return;
  }
  if (landing.crossSlot && focusModeOpen()) {
    // Leaving focus mode uncovers the transcript, and acks it from there instead.
    awaitLandingView(landing, askedOn, viewGeneration);
    void hearLandingThenAcknowledge(landing, askedOn, viewGeneration, reading);
    return;
  }
  askedOn.send(JSON.stringify({ type: "answer_shown", landing_id: landing.landingId }));
  noteLanding(landing, "shown");
}

async function hearLandingThenAcknowledge(landing, askedOn, viewGeneration, reading) {
  if (landingsPlayed.has(landing.landingId)) return;
  landingsPlayed.add(landing.landingId);
  if (landingsPlayed.size > LANDINGS_AWAITING_VIEW_MAX) {
    landingsPlayed.delete(landingsPlayed.values().next().value);
  }
  let reply = landingReply(landing);
  // Drawn from history before its audio was stored: the store says what it has now.
  if (!reply?.dataset.audioUrl) {
    if (await (reading ?? readLanding(landing, askedOn, viewGeneration))) {
      reply = landingReply(landing);
    }
    if (landingAckSuperseded(landing, askedOn, viewGeneration)) return;
  }
  if ((typeof speakerOverride !== "undefined" && !speakerOverride)
    || (typeof isHardLocked === "function" && isHardLocked())) {
    noteLanding(landing, "not heard");
    return;
  }
  noteLanding(landing, "playing");
  let heard = false;
  try {
    heard = await (
      window.Companion?.playMessage?.(reply, { autoAdvanceEnabled: false })
      ?? Promise.resolve(false)
    );
  } catch (error) {
    console.warn("[landing] could not play the answer it landed with", error);
  }
  const stillAllowed = (typeof speakerOverride === "undefined" || speakerOverride)
    && !(typeof isHardLocked === "function" && isHardLocked());
  const audiblyPlaying = window.Companion?.isPlayingArchivedAudibly
    ? window.Companion.isPlayingArchivedAudibly(reply)
    : true;
  if (!heard || !stillAllowed || !audiblyPlaying) {
    noteLanding(landing, "not heard");
    return;
  }
  if (typeof noteArchivedReplyStarted === "function" && reply?.dataset?.turnId) {
    noteArchivedReplyStarted(landing.sessionId, reply.dataset.turnId);
  }
  // Acked from the transcript meanwhile, or the page moved on: nothing more to say.
  if (!landingsAwaitingView.delete(landing.landingId)) return;
  if (landingAckSuperseded(landing, askedOn, viewGeneration)) return;
  askedOn.send(JSON.stringify({ type: "answer_shown", landing_id: landing.landingId }));
  noteLanding(landing, "heard");
}

// The conversation was leaving and took no new turn: the words wait, as words
// typed offline do, and go out on the next connection.
function holdRefusedTypedText(text, sourceChannel) {
  const index = pendingTypedEchoes.findIndex(
    (pending) => pending.text === text && pending.channel === sourceChannel,
  );
  if (index < 0) return false;
  const [{ element, timer, sessionId, ownershipToken, clientTurnId }] = pendingTypedEchoes.splice(index, 1);
  clearTimeout(timer);
  element.removeAttribute("data-awaiting-echo");
  const targetSessionId = sessionId ?? null;
  if (targetSessionId === null && ownershipToken !== conversationOwnershipToken) {
    element.remove();
    restoreUndeliverableQueuedText(text);
    return true;
  }
  element.dataset.queued = "true";
  queuedMessages.push({
    text,
    clientTurnId,
    sessionId: targetSessionId,
    ownershipToken,
    bubble: element,
  });
  return true;
}

function handleDurableAssistantMessage(msg, dataChannel) {
  if (msg.type === "user_text_refused" && typeof msg.text === "string") {
    if (holdRefusedTypedText(msg.text, dataChannel)) window.Sessions?.openingTurn(openSessionId);
    return true;
  }
  if (msg.type === "retry_reply_status" && msg.session_id === openSessionId
      && Number.isSafeInteger(msg.failed_turn_id)) {
    const retry = chat.querySelector(`[data-retry-reply="${msg.failed_turn_id}"]`);
    if (retry && msg.status === "accepted") retry.closest(".msg").hidden = true;
    retry?.remove();
  }
  if (msg.type === "transcript" && msg.role === "user" && msg.text) {
    window.Sessions?.openingTurn(msg.session_id || openSessionId, msg.text);
  }
  if (msg.type === "transcript" || msg.type === "transcript_audio") noteReplyVoice(msg);
  // The durable audio for a reply whose words already arrived.
  if ((msg.type === "transcript" || msg.type === "transcript_audio")
      && msg.text && msg.role === "assistant" && msg.owner_generation
      && msg.session_id && Number.isSafeInteger(msg.id)) {
    applyDurableAssistantEvent(msg, dataChannel);
    return true;
  }
  return false;
}

function rememberReadTranscript(sessionId, detail) {
  noteConversationRead(sessionId, detail);
  activeTranscriptGeneration = detail.owner_generation || null;
  if (activeTranscriptGeneration) persistTranscript({
    sessionId, generation: activeTranscriptGeneration, rows: detail.turns || [],
  });
}

function renderSessionFrame(msg) {
  if (activeTranscriptGeneration && msg.owner_generation !== activeTranscriptGeneration) return false;
  activeTranscriptGeneration = msg.owner_generation || null;
  // Drawn from a history window, not a read: the next per-turn read is a full one.
  if (!historyLoaded) forgetConversationReads();
  if (activeTranscriptGeneration && msg.session_id && !savedTranscript(msg.session_id)) {
    persistTranscript({ sessionId: msg.session_id,
      generation: activeTranscriptGeneration, rows: msg.turns || [] });
  }
  renderHistoryOnce(
    msg.session_id,
    msg.turns || [],
    msg.resumed,
    msg.persona,
    msg.voice_intakes || [],
  );
  if (msg.session_id && msg.session_id === openSessionId) {
    window.Sessions?.sessionReady(msg.session_id, !msg.resumed && !msg.turns?.length);
  }
  return true;
}

function applyVoiceIntakeOutcome(msg) {
  if (!observeVoiceIntakeRevision(msg)) return;
  if (msg.retryable === true) showVoiceRecovery(msg);
  else {
    removeVoiceRecovery(msg.turn_id);
    settleDurableAudioOutcome(msg.turn_id, msg.session_id, msg.status, msg.quiet === true);
  }
}

function renderOfferTranscript(answer, transcript) {
  activeTranscriptGeneration = answer.owner_generation || null;
  if (authoritativeTranscript?.sessionId !== answer.session_id
      || authoritativeTranscript?.generation !== activeTranscriptGeneration) authoritativeTranscript = null;
  if (transcript) {
    noteConversationRead(answer.session_id, transcript);
    replaceAuthoritativeTranscript(answer.session_id, transcript.turns || [],
      activeTranscriptGeneration, answer.persona, transcript.voice_intakes || [],
      transcript.publication_watermark);
  } else {
    if (!historyLoaded) forgetConversationReads();
    if (answer.session_id && activeTranscriptGeneration && !savedTranscript(answer.session_id)) {
      persistTranscript({ sessionId: answer.session_id,
        generation: activeTranscriptGeneration, rows: answer.turns || [] });
    }
    renderHistoryOnce(answer.session_id, answer.turns || [], answer.resumed,
      answer.persona, answer.voice_intakes || []);
  }
}

function transcriptReadLifetime(sessionId) {
  const controller = new AbortController();
  const cancel = () => controller.abort();
  const options = {signal: controller.signal};
  document.addEventListener("therapy:account-changed", cancel, options);
  document.addEventListener("therapy:data-reset", cancel, options);
  document.addEventListener("therapy:session-deleted", event => {
    if (!sessionId || sessionId === event.detail?.sessionId) cancel();
  }, options);
  return controller;
}

// A cached tail can supply words only after the server has matched its exact rows.
async function fetchTranscriptTail(path, {arrival = false, full = false, sessionId = null} = {}) {
  const cache = window.TranscriptCache;
  const gate = window.TherapyAccountGate;
  const account = gate?.accountId ?? await gate?.accountReady;
  const generation = gate?.ownerGeneration;
  const lifetime = transcriptReadLifetime(sessionId);
  const checkOwner = () => {
    if (lifetime.signal.aborted || gate?.accountId !== account || gate?.ownerGeneration !== generation) {
      throw new DOMException("Account changed", "AbortError");
    }
  };
  const read = async headers => {
    checkOwner();
    if (account) headers = {...headers, "X-Therapy-Account": account};
    const response = await api(path, {headers, cache: "no-store", signal: lifetime.signal});
    checkOwner();
    return response;
  };
  try {
    if (full) return await read();
    if (arrival && account) await cache?.prepareLanding?.(lifetime.signal);
    let headers;
    try { headers = await cache?.headers(); } catch { /* Storage unavailable. */ }
    const response = await read(headers || { "X-Therapy-Tail": "1" });
    const detail = arrival ? response.landing : response;
    if (detail?.tail_digest && !Array.isArray(detail.turns)) {
      let hydrated;
      try { hydrated = await cache?.hydrate(detail); } catch { /* Cache entry evicted. */ }
      checkOwner();
      if (!Array.isArray(hydrated?.turns)) return await read({ "X-Therapy-Tail": "1" });
      if (!arrival) return hydrated;
      response.landing = hydrated;
    }
    return response;
  } finally {
    lifetime.abort();
  }
}

function readSessionTail(sessionId, place = null) {
  // A refresh while reading back can be anchored on a turn outside the latest page.
  return fetchTranscriptTail(`/api/sessions/${encodeURIComponent(sessionId)}`, {sessionId, full: Boolean(place)});
}

// The gate may allow startup reads before onboarding and the launch cover finish.
async function cacheAfterUnlock(detail, save) {
  const cache = window.TranscriptCache;
  if (!cache) return;
  const gate = window.TherapyAccountGate;
  const account = gate?.accountId;
  const generation = gate?.ownerGeneration;
  if (!account || !generation || (detail && detail.owner_generation !== generation)) return;
  const view = conversationViewGeneration;
  if (document.documentElement.classList.contains("therapy-covered")) {
    const controller = transcriptReadLifetime();
    document.addEventListener("therapy:device-sharing", () => controller.abort(), {signal: controller.signal});
    try { await waitForPageUncovered(controller.signal); }
    catch { return; }
    finally { controller.abort(); }
  }
  if (view !== conversationViewGeneration || gate.accountId !== account || gate.ownerGeneration !== generation
      || (detail && openSessionId !== detail.session?.id)) return;
  try { await save(cache); } catch { /* An unavailable cache cannot prevent reading. */ }
}

let olderTranscriptPage = null;

function startHistoryPaging(sessionId, detail) {
  olderTranscriptPage = Number.isSafeInteger(detail.older_before) ? {
    sessionId, before: detail.older_before, generation: detail.owner_generation,
    view: conversationViewGeneration, account: window.TherapyAccountGate?.accountId,
  } : null;
  if (detail.tail_digest) void cacheAfterUnlock(detail, cache => cache.remember(detail));
}

async function loadOlderTranscript() {
  const page = olderTranscriptPage;
  if (!page || page.loading) return;
  const current = () => page === olderTranscriptPage && page.sessionId === openSessionId
    && page.view === conversationViewGeneration && page.generation === activeTranscriptGeneration
    && page.account === window.TherapyAccountGate?.accountId
    && (!window.TherapyAccountGate?.ownerGeneration || page.generation === window.TherapyAccountGate.ownerGeneration);
  if (!current()) return;
  page.patience ??= Reconnect.patience();
  page.loading = true;
  try {
    const detail = await fetchTranscriptTail(`/api/sessions/${encodeURIComponent(page.sessionId)}?before=${page.before}`,
      {sessionId: page.sessionId, full: true});
    if (!current() || detail.session?.id !== page.sessionId || detail.owner_generation !== page.generation) return;
    const place = readingPlace();
    for (const turn of detail.turns) {
      if (!messageForTurn(page.sessionId, turn.id)) {
        addMessage(turn.role, turn.text, turn.language, turn, detail.session.persona);
      }
    }
    // Older rows cannot move the live delta cursor, even if the server saw a later turn.
    if (Number.isSafeInteger(detail.older_before) && detail.older_before < page.before) {
      page.before = detail.older_before;
    } else olderTranscriptPage = null;
    returnToReadingPlace(place);
    page.patience.stop();
  } catch (error) {
    if (!current() || error.name === "AbortError") return;
    const told = !Reconnect.mayPass(error) || page.patience.failed(() => { void loadOlderTranscript(); });
    if (told) Toast.show({ message: I18n.t("connectionFailed"), duration: 4000, noticeKey: "connection-failed" });
  } finally {
    page.loading = false;
  }
}
