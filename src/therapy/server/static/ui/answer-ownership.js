const VOICE_CLIENT_CAPABILITIES = Object.freeze(["durable_voice_acceptance_v1", "ordered_reply_receipts_v1"]);

// Durable display receipts refer to the same transcript generation as the
// committed answer. Keep the rows and their generation in one storage write.
let activeTranscriptGeneration = null;
let durableTranscript = null;
let authoritativeTranscript = null;
const pendingAssistantAttachments = new Map();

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

function transcriptStorageKey(sessionId) {
  return `transcript:${sessionId}`;
}

function savedTranscript(sessionId) {
  try {
    const saved = JSON.parse(localStorage.getItem(transcriptStorageKey(sessionId)));
    return saved?.sessionId === sessionId && typeof saved.generation === "string"
      && Array.isArray(saved.rows) ? saved : null;
  } catch {
    return null;
  }
}

function persistTranscript(state) {
  try {
    localStorage.setItem(transcriptStorageKey(state.sessionId), JSON.stringify(state));
    durableTranscript = state;
    return true;
  } catch {
    return false;
  }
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
    && (message.type !== "transcript_audio" || (row.has_audio && row.peaks === message.peaks))
    && (!Number.isSafeInteger(message.audio_duration_ms)
      || row.audio_duration_ms === message.audio_duration_ms));
}

function persistTranscriptEvent(message) {
  if (!message.owner_generation) return true; // legacy server
  if (!message.session_id || !Number.isSafeInteger(message.id)) return false;
  const current = durableTranscript?.sessionId === message.session_id
    ? durableTranscript : savedTranscript(message.session_id);
  const rows = current?.generation === message.owner_generation ? [...current.rows] : [];
  const index = rows.findIndex((row) => row.id === message.id);
  // Attachments may arrive before a duplicate text event. Preserve attachment
  // data across replay of words for the same durable answer.
  const { display_token: _receipt, ...row } = message;
  if (index < 0) rows.push(row);
  else rows[index] = { ...rows[index], ...row, has_audio: row.has_audio || rows[index].has_audio };
  return persistTranscript({
    sessionId: message.session_id, generation: message.owner_generation, rows,
    publicationWatermark: current?.generation === message.owner_generation
      ? current.publicationWatermark : 0,
  });
}

function applyDurableAssistantEvent(message, channel) {
  const { owner_generation: generation, session_id: sessionId, id } = message;
  const key = JSON.stringify([generation, sessionId, id]);
  const current = durableTranscript?.sessionId === sessionId
    ? durableTranscript : savedTranscript(sessionId);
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
    ? { ...message, has_audio: pending.has_audio, peaks: pending.peaks,
      audio_duration_ms: pending.audio_duration_ms ?? message.audio_duration_ms } : message;
  if (!persistTranscriptEvent(merged)) return;
  pendingAssistantAttachments.delete(key);

  if (!transcriptEventInSnapshot(merged) && !upgradePersistedMessage(merged.role, merged.text, merged)) {
    addMessage(merged.role, merged.text, merged.language, merged);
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

function replaceAuthoritativeTranscript(sessionId, rows, generation, persona, intakes, watermark = 0) {
  const awaitingEchoes = [...chat.querySelectorAll(".msg[data-awaiting-echo]")];
  setOpenSession(sessionId);
  activeTranscriptGeneration = generation;
  pendingAssistantAttachments.clear();
  const snapshot = { sessionId, generation, rows,
    publicationWatermark: Number.isSafeInteger(watermark) ? watermark : 0 };
  authoritativeTranscript = persistTranscript(snapshot) ? snapshot : null;
  historyLoaded = true;
  clearTranscriptSkeleton();
  renderedLanguage = "";
  chat.replaceChildren();
  for (const row of rows) addMessage(row.role, row.text, row.language, row, persona);
  for (const element of awaitingEchoes) chat.appendChild(element);
  drawQueuedMessagesForOpenSession();
  for (const entry of audioTurnOutbox.values()) ensurePendingAudioTurnBubble(entry);
  ensureUnsentAudioTurnDraftBubbles();
  ensureAudioTurnAdmissionNotice();
  reconcileDurableVoiceIntakeHistory(intakes);
  scrollTranscriptToLatest();
}

async function transcriptForOffer(answer) {
  const sessionId = answer.session_id;
  const generation = answer.owner_generation || null;
  if (!sessionId || !generation) return null;
  const saved = savedTranscript(sessionId);
  if (!saved && openSessionId !== sessionId) return null;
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
  }
}

function clearVoiceRetryAttempt(turnId) {
  const pending = pendingDurableAudioTurns.get(turnId);
  if (pending) {
    clearTimeout(pending.statusTimer);
    clearTimeout(pending.deadlineTimer);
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

function showVoiceRecovery(intake) {
  const { turn_id: turnId, session_id: sessionId, status, revision } = intake;
  if (openSessionId !== sessionId || !Number.isSafeInteger(revision)) return;
  const selector = `[data-voice-recovery="${CSS.escape(turnId)}"]`;
  const existing = chat.querySelector(selector);
  if (existing && Number(existing.dataset.voiceRecoveryRevision) >= revision) return;
  clearDurableVoiceNotice(turnId);
  if (audioTurnOutbox.has(turnId) || unsentAudioTurnDrafts.has(turnId)) {
    settleAcceptedAudioTurn(turnId, { keepFirstRender: true });
  }
  clearVoiceRetryAttempt(turnId);
  existing?.remove();
  chat.querySelector(`[data-voice-audio-failed="${CSS.escape(turnId)}"]`)?.remove();
  const note = addMessage(status === "audio_failed" ? "assistant" : "user", I18n.t(
    status === "audio_failed" ? "voiceAudioRetry" : "voiceRecordingRetry",
  ), null);
  note.dataset.voiceRecovery = turnId;
  note.dataset.voiceRecoveryRevision = String(revision);
  const retry = document.createElement("button");
  retry.type = "button";
  retry.className = "voice-unsent-send";
  retry.textContent = I18n.t("tryAgainNow");
  let needsReconciliation = false;
  retry.addEventListener("click", async () => {
    if (retry.disabled || openSessionId !== sessionId || !note.isConnected) return;
    retry.disabled = true;
    const view = conversationViewGeneration;
    const ownsView = () => openSessionId === sessionId
      && conversationViewGeneration === view && note.isConnected;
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
        const detail = await api(sessionPath, { signal: controller.signal, cache: "no-store" });
        if (!ownsView() || !Array.isArray(detail.voice_intakes)) return;
        const inProgress = detail.voice_intakes.some((item) => item?.status === "processing");
        reconcileCanonicalVoiceTurns((detail.turns || []).filter(
          (turn) => !inProgress || turn?.role !== "assistant" || spokenTurnAudio(turn),
        ));
        reconcileDurableVoiceIntakeHistory(detail.voice_intakes);
        const current = detail.voice_intakes.find((item) => item?.turn_id === turnId);
        if (!current) note.remove();
        // Only the same authoritative, retryable revision can make another POST safe.
        needsReconciliation = !(current?.revision === revision && current.retryable === true);
        return;
      }
      // A successful retry moves the durable revision forward before its status read.
      observeVoiceIntakeRevision({ turn_id: turnId, session_id: sessionId, revision: revision + 1 });
      setVoiceStatus(note, "voiceMessageStillProcessing");
      pendingDurableAudioTurns.set(turnId, {
        bubble: note, sessionId, manualRetry: true, pendingSince: firstRenderOf(turnId) ?? performance.now(),
        processingReportedAt: performance.now(), statusTimer: null, deadlineTimer: null,
      });
      void refreshDurableVoiceStatus(turnId);
    } catch (_) {
      // A conflicted revision keeps reading on later clicks, even if this read failed.
    } finally {
      clearTimeout(timer);
      if (ownsView()) retry.disabled = false;
    }
  });
  note.appendChild(retry);
}

function reconcileCanonicalVoiceTurns(turns) {
  for (const turn of turns || []) {
    const clientTurnId = typeof turn?.client_turn_id === "string"
      ? turn.client_turn_id : null;
    if (clientTurnId) {
      if (!durableVoiceNotices.has(clientTurnId)) forgetAudioTurnFirstRender(clientTurnId);
      const selector = `[data-client-turn-id="${CSS.escape(clientTurnId)}"]`;
      const pending = pendingDurableAudioTurns.get(clientTurnId);
      // Its waiting bubble names no turn: the words take its place.
      const existing = chat.querySelector(selector)
        || (pending && !pending.manualRetry && pending.bubble?.isConnected ? pending.bubble : null);
      if (!existing?.dataset.turnId) {
        const before = chat.lastChild;
        const message = addMessage(turn.role, turn.text, turn.language, turn);
        if (existing && message.dataset.presentationSeq) {
          existing.remove();
        } else if (existing) {
          // A language divider travels with the message it introduces.
          const appended = [];
          for (let node = before.nextSibling; node; node = node.nextSibling) appended.push(node);
          existing.replaceWith(...appended);
        }
      } else if (turn.role === "user") {
        upgradePersistedMessage(turn.role, turn.text, turn);
      }
      if (pending?.manualRetry) continue;
      if (pending) {
        clearTimeout(pending.statusTimer);
        clearTimeout(pending.deadlineTimer);
      }
      pendingDurableAudioTurns.delete(clientTurnId);
      continue;
    }
    if (upgradePersistedMessage(turn.role, turn.text, turn)) continue;
    // An identity-free replay cannot prove it is new; the live/history merge
    // already rendered it, so appending would duplicate every legacy payload.
    if (turn.id == null || !turn.session_id) continue;
    const duplicate = [...chat.querySelectorAll(".msg")].some(
      (message) => message.dataset.turnId === String(turn.id)
        && message.dataset.sessionId === String(turn.session_id),
    );
    if (duplicate) continue;
    addMessage(turn.role, turn.text, turn.language, turn);
  }
}

function markDurableVoiceRetryable(turnId) {
  const pending = pendingDurableAudioTurns.get(turnId);
  if (!pending || pending.status) return;
  if (pending.manualRetry) {
    scheduleDurableVoiceReconciliation(turnId, pending);
    return;
  }
  const bubble = pending?.bubble;
  if (!bubble?.isConnected) return;
  clearTimeout(pending.statusTimer);
  clearTimeout(pending.deadlineTimer);
  pending.statusTimer = null;
  pending.deadlineTimer = null;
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
  const bubble = (pending?.manualRetry ? null : pending?.bubble)
    || audioTurnOutbox.get(turnId)?.pendingBubble;
  return bubble?.isConnected ? bubble : null;
}

function settleDurableAudioTranscript(turnId, sessionId) {
  const pending = pendingDurableAudioTurns.get(turnId);
  if (!pending) {
    if (!durableVoiceNotices.has(turnId)) forgetAudioTurnFirstRender(turnId);
    return false;
  }
  if (pending.sessionId && sessionId && pending.sessionId !== sessionId) return false;
  if (pending.manualRetry) return false;  // Existing words do not settle the new attempt.
  clearTimeout(pending.statusTimer);
  clearTimeout(pending.deadlineTimer);
  pending.bubble?.remove();
  pendingDurableAudioTurns.delete(turnId);
  if (!durableVoiceNotices.has(turnId)) forgetAudioTurnFirstRender(turnId);
  return true;
}

function reconcileDurableVoiceIntakeHistory(intakes) {
  const ordinals = new Map(
    intakes
      .filter((intake) => typeof intake?.turn_id === "string")
      .map((intake) => [intake.turn_id, Number(intake.ordinal)]),
  );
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
        clearTimeout(pending.deadlineTimer);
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
        clearTimeout(pending.deadlineTimer);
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
          statusTimer: null, deadlineTimer: null,
        };
        pending.bubble = bubble;
        pendingDurableAudioTurns.set(turnId, pending);
      }
      if (pending.bubble && !pending.bubble.isConnected) chat.appendChild(pending.bubble);
      if (pending.status !== status) {
        settleDurableAudioOutcome(turnId, intake.session_id, status);
      }
      const later = [...chat.querySelectorAll("[data-client-turn-id]")].find(
        (element) => (ordinals.get(element.dataset.clientTurnId) ?? Infinity)
          > Number(intake.ordinal),
      );
      if (later && pending.bubble !== later) later.before(pending.bubble);
      continue;
    }
    let pending = pendingDurableAudioTurns.get(turnId);
    if (!pending || !pending.bubble) {
      const bubble = document.createElement("div");
      bubble.className = "msg user";
      bubble.dataset.clientTurnId = turnId;
      bubble.dataset.voicePending = "true";
      bubble.dataset.voiceTranscribing = "true";
      setVoiceStatus(bubble, "voiceMessageTranscribing");
      chat.appendChild(bubble);
      pending = pending || {
        bubble: null, sessionId: intake.session_id || null,
        statusTimer: null, deadlineTimer: null, pendingSince: drawnSince,
      };
      pending.bubble = bubble;
      pendingDurableAudioTurns.set(turnId, pending);
    } else if (pending.bubble && !pending.bubble.isConnected) {
      chat.appendChild(pending.bubble);
    }
    pending.statusReadOwed = true;
    scheduleDurableVoiceResolution(
      turnId, pending, intake.accepted_at, intake.age_ms,
    );
    const later = [...chat.querySelectorAll("[data-client-turn-id]")].find(
      (element) => (ordinals.get(element.dataset.clientTurnId) ?? Infinity)
        > Number(intake.ordinal),
    );
    if (later && pending.bubble !== later) later.before(pending.bubble);
  }
}

async function readLanding(landing, askedOn, viewGeneration) {
  let detail;
  try {
    detail = await api(`/api/sessions/${encodeURIComponent(landing.sessionId)}`, { cache: "no-store" });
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
  noteLanding(landing, "playing");
  let heard = false;
  try {
    heard = await (window.Companion?.playMessage?.(reply) ?? Promise.resolve(false));
  } catch (error) {
    console.warn("[landing] could not play the answer it landed with", error);
  }
  if (!heard) {
    noteLanding(landing, "not heard");
    return;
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
  const [{ element, timer, sessionId, ownershipToken }] = pendingTypedEchoes.splice(index, 1);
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
    sessionId: targetSessionId,
    ownershipToken,
    bubble: element,
  });
  return true;
}

function handleDurableAssistantMessage(msg, dataChannel) {
  if (msg.type === "user_text_refused" && typeof msg.text === "string") {
    holdRefusedTypedText(msg.text, dataChannel);
    return true;
  }
  if (msg.type === "retry_reply_status" && msg.session_id === openSessionId
      && Number.isSafeInteger(msg.failed_turn_id)) {
    chat.querySelector(`[data-retry-reply="${msg.failed_turn_id}"]`)?.remove();
  }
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
  activeTranscriptGeneration = detail.owner_generation || null;
  if (activeTranscriptGeneration) persistTranscript({
    sessionId, generation: activeTranscriptGeneration, rows: detail.turns || [],
  });
}

function renderSessionFrame(msg) {
  if (activeTranscriptGeneration && msg.owner_generation !== activeTranscriptGeneration) return false;
  activeTranscriptGeneration = msg.owner_generation || null;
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
    replaceAuthoritativeTranscript(answer.session_id, transcript.turns || [],
      activeTranscriptGeneration, answer.persona, transcript.voice_intakes || [],
      transcript.publication_watermark);
  } else {
    if (answer.session_id && activeTranscriptGeneration && !savedTranscript(answer.session_id)) {
      persistTranscript({ sessionId: answer.session_id,
        generation: activeTranscriptGeneration, rows: answer.turns || [] });
    }
    renderHistoryOnce(answer.session_id, answer.turns || [], answer.resumed,
      answer.persona, answer.voice_intakes || []);
  }
}
