(() => {
  "use strict";

  const DOCK_QUERY = "(min-width: 60rem)";
  const LONG_PRESS_MS = 550;
  const SWIPE_OPEN_PX = 60;
  const SWIPE_WIDTH_PX = 176;
  const ARCHIVE_KEY = "archivedSessions";
  const elements = {};
  const state = {
    initialized: false,
    open: false,
    sessions: [],
    live: null,
    ending: new Set(),
    connecting: null,
    refreshSequence: 0,
    archived: readArchived(),
    focusReturn: null,
    contentQuery: "",
    contentMatches: new Map(),
    contentRank: new Map(),
    contentTimer: null,
    settledCount: null,
    refusedByLock: false,
    placed: null,
    docked: false,
    tries: null,
  };

  window.Sessions = Object.freeze({
    init, open, close, refresh, sessionReady, openingTurn, markEnded,
    isOpen: () => state.open,
    isEnding: id => state.ending.has(id),
    hasPendingEnd: () => state.ending.size > 0,
  });

  function init() {
    if (state.initialized) return;
    elements.scrim = document.getElementById("sessions-scrim");
    elements.panel = document.getElementById("sessions-panel");
    elements.close = document.getElementById("sessions-close");
    elements.search = document.getElementById("session-search");
    elements.searchClear = document.getElementById("session-search-clear");
    elements.count = document.getElementById("session-count");
    elements.list = document.getElementById("session-list");
    elements.newButton = document.getElementById("session-new");
    if (!elements.scrim || !elements.panel || !elements.list) return;
    state.initialized = true;
    elements.scrim.addEventListener("click", close);
    elements.close.addEventListener("click", close);
    elements.search.addEventListener("input", onSearchInput);
    elements.searchClear.addEventListener("click", () => clearSearch());
    elements.newButton.addEventListener("click", () => {
      close();
      dispatch("therapy:session-new", {});
    });
    document.addEventListener("keydown", onKeydown);
    document.addEventListener("therapy:text-submit", () => {
      if (!openSessionId && state.connecting?.owner !== conversationOwnershipToken) {
        state.connecting = { owner: conversationOwnershipToken, started: new Date().toISOString() };
      }
      if (state.open) queueMicrotask(syncOpening);
    });
    document.addEventListener("therapy:account-changed", () => {
      state.archived = readArchived();
      state.connecting = state.live = null;
      state.ending.clear();
      syncOpening();
    });
    document.addEventListener("therapy:uncovered", () => {
      if (state.open && state.refusedByLock) void refresh();
    });
    window.Transport?.subscribe((next, previous) => {
      if (next !== previous && state.open) syncOpening();
    });
    window.matchMedia?.(DOCK_QUERY).addEventListener("change", reconcileDock);
    reconcileDock();
  }

  async function open({ focusSearch = false } = {}) {
    init();
    if (docked() || (state.open && focusSearch)) { elements.search?.focus(); return; }
    if (!state.initialized || state.open) return;
    state.focusReturn = document.activeElement;
    state.open = true;
    elements.scrim.hidden = false;
    elements.panel.hidden = false;
    document.documentElement.classList.add("sessions-open");
    requestAnimationFrame(() => {
      elements.scrim.classList.add("show");
      elements.panel.classList.add("show");
    });
    elements.panel.setAttribute("aria-hidden", "false");
    // Touch opens leave the list clear of the soft keyboard. Ctrl/Cmd+K
    // explicitly requests search, including on tablets with a keyboard.
    if (focusSearch || finePointer()) elements.search.focus();
    else elements.panel.focus();
    syncOpening();
    showCurrent();
    state.tries?.stop();
    await refresh();
  }

  function close() {
    // Opening a conversation or starting a new one calls this; a docked rail
    // stays put through both, so it is only ever the slide-over that closes.
    if (docked()) return;
    if (!state.open) return;
    state.open = false;
    elements.scrim.classList.remove("show");
    elements.panel.classList.remove("show");
    elements.panel.setAttribute("aria-hidden", "true");
    document.documentElement.classList.remove("sessions-open");
    // Hidden once the slide-out has run its full --dur, not halfway through it.
    const slide = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--dur")) * 1000 || 420;
    window.setTimeout(() => {
      if (state.open) return;
      elements.scrim.hidden = true;
      elements.panel.hidden = true;
    }, reducedMotion() ? 0 : slide + 40);
    if (state.focusReturn instanceof HTMLElement) state.focusReturn.focus();
  }

  function markEnded(id) {
    if (!id) return;
    // Acknowledgement precedes the finalizer's write, sometimes by several list reads.
    state.ending.add(id);
    void window.TranscriptCache?.ended?.(id);
    if (state.live?.id === id) state.live = null;
    if (resumableSessionId === id) resumableSessionId = null;
    if (state.open) renderBackground();
  }

  function sessionReady(id, fresh) {
    const resumed = state.ending.delete(id);
    window.TranscriptCache?.opened?.(id);
    // A late greeting can confirm the peer without claiming a previous account's cold send.
    const cold = pendingTypedEchoes.find(item => item.channel === channel && item.sessionId === null);
    const opening = fresh && !state.sessions.some(row => row.id === id)
      && (!cold || cold.ownershipToken === state.connecting?.owner || (liveHere(id) && state.live.opening));
    state.live = { id, peer: peerConnectionId, channel, opening, started: new Date().toISOString() };
    state.connecting = null;
    if (resumed || state.sessions.some(row => row.id === id && row.ended_at !== null)) renderBackground();
    else syncOpening();
    if (state.open) void refresh({ background: true });
  }

  function liveHere(id) {
    return state.live?.id === id && openSessionId === id
      && state.live.peer === peerConnectionId && isActiveChannel(state.live.channel);
  }

  function syncOpening() {
    if (openingRow() || elements.list.querySelectorAll("[data-opening]").length) renderBackground();
  }

  // A cold send moves from the outbox to the channel before its session has an ID.
  function openingRow() {
    const connecting = state.connecting;
    if (connecting && !openSessionId && (!resumableSessionId || freshConversationWanted)
        && connecting.owner === conversationOwnershipToken
        && [Transport.STATES.CONNECTING, Transport.STATES.CONNECTED].includes(Transport.state)) {
      const entry = isActiveChannel()
        ? pendingTypedEchoes.find(item => item.channel === channel && item.sessionId === null
            && item.ownershipToken === connecting.owner && item.element.isConnected)
        : queuedMessages.find(item => item.sessionId === null && item.ownershipToken === connecting.owner
            && item.bubble?.isConnected);
      if (entry) return {
        id: null, started_at: connecting.started, title: entry.text.slice(0, 80), opening: true,
      };
    }
    const live = state.live;
    if (!live?.opening || !liveHere(live.id)) return null;
    const text = live.first || pendingTypedEchoes.find(pending =>
      pending.channel === live.channel && (pending.sessionId === null || pending.sessionId === live.id)
      && pending.ownershipToken === conversationOwnershipToken)?.text;
    return text ? {
      id: live.id, started_at: live.started, title: text.slice(0, 80), turn_count: 1, opening: true,
    } : null;
  }

  function openingTurn(id, text) {
    if (!text && state.connecting) syncOpening();
    if (!state.live?.opening || state.live.first || !liveHere(id)) return;
    // A refused send goes back to the outbox and no longer represents a stored turn.
    if (text) state.live.first = text.slice(0, 80);
    if (state.open) renderBackground();
    // Closed too: this stand-in row is lost on a reconnect, and an opening shows the last read.
    if (text) void refresh({ background: true });
  }

  function renderBackground() {
    const { list } = elements;
    if (list.querySelector(".session-rename-input")) return;
    const scrollTop = list.scrollTop;
    const reading = scrollTop > 0 ? [...list.querySelectorAll("[data-session-id]")]
      .map(row => ({ id: row.dataset.sessionId, top: row.getBoundingClientRect().top }))
      .filter(row => row.top >= list.getBoundingClientRect().top) : [];
    render();
    list.scrollTop = scrollTop;
    // Rows can appear or grow above the ones being read, so hold a row, not an offset.
    for (const { id, top } of reading) {
      const row = list.querySelector(`[data-session-id="${CSS.escape(id)}"]`);
      if (!row) continue;
      list.scrollTop += row.getBoundingClientRect().top - top;
      break;
    }
  }

  // The browser keeps the list's offset while the panel is hidden. Only a current
  // conversation moves it from where the last visit ended.
  function showCurrent() {
    const { list } = elements;
    state.placed = null;
    if (elements.search.value.trim()) return;
    const rows = [...list.querySelectorAll(".session-row")];
    const active = rows.filter(row => row.querySelector(".session-active"));
    // The docked list can fill before app.js, which owns openSessionId, has loaded.
    const openId = typeof openSessionId === "string" ? openSessionId : null;
    const onScreen = row => row.dataset.sessionId === openId;
    const current = rows.find(row => row.dataset.opening)
      || active.find(onScreen) || active[0] || rows.find(onScreen);
    if (current) {
      list.scrollTop = 0;
      const view = list.getBoundingClientRect();
      const { top, bottom } = current.getBoundingClientRect();
      // Clear of the date heading, which sticks to the top of the list.
      const heading = list.querySelector(".session-group").offsetHeight;
      if (bottom > view.bottom) list.scrollTop = top - view.top - heading;
    }
    state.placed = list.scrollTop;
  }

  async function refresh({ background = false } = {}) {
    if (!state.initialized) return;
    const sequence = ++state.refreshSequence;
    elements.list.setAttribute("aria-busy", "true");
    try {
      const response = await fetch("/api/sessions");
      state.refusedByLock = response.status === 423;
      if (state.refusedByLock) return; // Not an error: asked for again after the unlock.
      if (!response.ok) throw new Error(`Request failed (${response.status})`);
      const payload = await response.json();
      if (sequence !== state.refreshSequence) return;
      state.tries?.stop();
      state.sessions = Array.isArray(payload.sessions) ? payload.sessions : [];
      for (const row of state.sessions) {
        if (row.ended_at != null) state.ending.delete(row.id);
      }
      const ids = new Set(state.sessions.map((session) => String(session.id)));
      if (state.live?.opening && ids.has(state.live.id)) {
        state.live.opening = false;
        state.live.first = null;
      }
      state.archived = new Set([...state.archived].filter((id) => ids.has(id)));
      writeArchived();
      const unmoved = state.placed === elements.list.scrollTop;
      renderBackground();
      if (unmoved) showCurrent();
      state.placed = null;
    } catch (error) {
      if (sequence !== state.refreshSequence) return;
      console.error("[session list refresh failed]", error);
      state.tries ??= Reconnect.patience();
      const told = state.tries.failed(() => {
        if (state.open && sequence === state.refreshSequence) void refresh({ background });
      });
      if (!told || (background && state.sessions.length)) return;
      elements.list.replaceChildren(empty(I18n.t("connectionFailed")));
    } finally {
      if (sequence === state.refreshSequence) elements.list.removeAttribute("aria-busy");
    }
  }

  // Compare without accents: a phone keyboard in PT/ES rarely produces them,
  // so "irmao" has to find "irmão".
  function fold(value) {
    return String(value ?? "")
      .normalize("NFD")
      .replace(/\p{Diacritic}/gu, "")
      .toLocaleLowerCase(I18n.locale());
  }

  // Scheduling first so the render below already knows a content pass is
  // pending and can dim the count instead of publishing a local-only figure.
  function onSearchInput() {
    scheduleContentSearch();
    render(); // instant: title + preview, no network
  }

  // The local pass covers titles and the last message. Anything said in the
  // middle of a conversation only the server can find, so that request is
  // debounced and merged in underneath — search never waits on the network.
  function scheduleContentSearch() {
    const query = elements.search.value.trim();
    if (state.contentTimer !== null) window.clearTimeout(state.contentTimer);
    state.contentTimer = null;
    if (!query) {
      state.contentQuery = "";
      state.contentMatches = new Map();
      state.contentRank = new Map();
      return;
    }
    state.contentTimer = window.setTimeout(() => void runContentSearch(query), 250);
  }

  function clearSearch(focusTarget = elements.search) {
    elements.search.value = "";
    scheduleContentSearch(); // empty query: cancels the timer, drops the hits
    render();
    if (focusTarget instanceof HTMLElement) focusTarget.focus();
  }

  async function runContentSearch(query) {
    state.contentTimer = null;
    try {
      const response = await fetch(`/api/sessions?q=${encodeURIComponent(query)}`);
      if (!response.ok) throw new Error(`Request failed (${response.status})`);
      const payload = await response.json();
      // A slower earlier request must not overwrite a newer one's results.
      if (elements.search.value.trim() !== query) return;
      const ranked = Array.isArray(payload.sessions) ? payload.sessions : [];
      state.contentQuery = query;
      // Two things arrive together: which conversations matched, and how well.
      // A title-only hit has no snippet but still holds its place in the order.
      state.contentRank = new Map(
        ranked.map((session, place) => [String(session.id), place]),
      );
      state.contentMatches = new Map(
        ranked
          .filter((session) => session.snippet)
          .map((session) => [String(session.id), session.snippet]),
      );
      render();
    } catch (error) {
      console.error("[conversation search failed]", error);
      render(); // otherwise the count stays dimmed forever on a failed pass
    }
  }

  // Built as DOM nodes, never as markup. Conversation text is user- and
  // model-authored: assembling a `<mark>` into a string and assigning it to
  // innerHTML would execute anything a conversation happened to contain.
  function snippetFor(session) {
    const raw = elements.search.value.trim();
    if (!raw || raw !== state.contentQuery) return null;
    const hit = state.contentMatches.get(String(session.id));
    if (!hit) return null;

    const line = document.createElement("p");
    line.className = "session-snippet";
    const who = document.createElement("span");
    who.className = "session-snippet-role";
    who.textContent = hit.role === "assistant"
      ? `${window.Companion?.displayName?.() || I18n.t("companion")}: `
      : `${I18n.t("you")}: `;
    line.append(who, ...marked(String(hit.text ?? ""), hit.ranges));
    return line;
  }

  // The server sends the line and the offsets to emphasise in it, in UTF-16
  // code units — the units `slice` counts — so they need no conversion here.
  // Ranges that overlap, invert or run past the end are skipped rather than
  // trusted: a wrong offset would cut a character in half rather than raise.
  function marked(text, ranges) {
    const nodes = [];
    let cursor = 0;
    for (const range of Array.isArray(ranges) ? ranges : []) {
      const [start, end] = Array.isArray(range) ? range : [];
      if (!(start >= cursor && end > start && end <= text.length)) continue;
      if (start > cursor) nodes.push(document.createTextNode(text.slice(cursor, start)));
      const mark = document.createElement("mark");
      mark.textContent = text.slice(start, end);
      nodes.push(mark);
      cursor = end;
    }
    if (cursor < text.length) nodes.push(document.createTextNode(text.slice(cursor)));
    return nodes;
  }

  function render() {
    if (!elements.list) return;
    const raw = elements.search.value.trim();
    const query = fold(raw);
    const ranked = raw && raw === state.contentQuery ? state.contentRank : new Map();
    const opening = openingRow();
    const sessions = opening ? [opening, ...state.sessions] : state.sessions;
    const matches = sessions.filter((session) => {
      if (!query) return true;
      if (ranked.has(String(session.id))) return true;
      return [session.title, session.preview]
        .filter((value) => typeof value === "string")
        .some((value) => fold(value).includes(query));
    });
    const active = matches.filter((session) => !state.archived.has(String(session.id)));
    const archived = matches.filter((session) => state.archived.has(String(session.id)));
    renderSearchChrome(raw, matches.length);
    elements.list.replaceChildren();

    if (query) {
      // Results are one ordered answer to a question. Pinning and date headings
      // organise browsing; re-grouping by either here would throw away the
      // ranking and put a passing mention from yesterday above the conversation
      // that was actually about the word. Matches the server has not scored yet
      // — the instant title pass, mid-debounce — fall in behind, newest first.
      for (const session of active.sort(byRank(ranked))) {
        elements.list.appendChild(sessionRow(session));
      }
    } else {
      const pinned = active.filter((session) => session.pinned === true);
      if (pinned.length) appendGroup(I18n.t("pinned"), pinned);
      let previous = "";
      for (const session of active.filter((item) => item.pinned !== true).sort(newestFirst)) {
        const group = dateGroup(session.started_at);
        if (group !== previous) {
          previous = group;
          elements.list.appendChild(groupHeading(I18n.t(group)));
        }
        elements.list.appendChild(sessionRow(session));
      }
    }
    if (archived.length) {
      elements.list.appendChild(groupHeading(
        I18n.t("archived").replace("{count}", String(archived.length)),
      ));
      for (const session of archived.sort(newestFirst)) {
        elements.list.appendChild(sessionRow(session, true));
      }
    }
    if (!matches.length) {
      // A blank list during a search reads as "search is broken"; name the query.
      elements.list.appendChild(empty(
        raw
          ? I18n.t("noConversationsMatch").replace("{query}", raw)
          : I18n.t("noConversations"),
      ));
      // The way out has to be a control, not a sentence telling you to find one.
      // Focus goes to the panel rather than the field: the button is about to
      // leave the DOM, and the person just asked to see the list, not to type.
      if (raw) elements.list.appendChild(actionRow(
        I18n.t("clearSearch"), () => clearSearch(elements.panel),
      ));
    }
  }

  // Count and clear button both belong to the field's own row, so a filtered
  // list costs no vertical space and the rows below it never shift.
  function renderSearchChrome(raw, matched) {
    if (!elements.count || !elements.searchClear) return;
    elements.searchClear.hidden = !raw;
    if (!raw) {
      elements.count.hidden = true;
      elements.count.textContent = "";
      state.settledCount = null;
      return;
    }
    // Mid-debounce only titles and previews have been searched, so this figure
    // undercounts — often to zero. Hold the last settled one and dim it rather
    // than flash a wrong number and correct it 250ms later. Nothing to hold on
    // the first keystroke, so show the local figure, dimmed.
    const pending = state.contentTimer !== null;
    const value = pending && state.settledCount !== null ? state.settledCount : matched;
    if (!pending) state.settledCount = matched;
    elements.count.hidden = false;
    elements.count.textContent = I18n.plural("searchResults", value);
    elements.count.classList.toggle("stale", pending);
  }

  function appendGroup(label, sessions) {
    elements.list.appendChild(groupHeading(label));
    for (const session of sessions.sort(newestFirst)) {
      elements.list.appendChild(sessionRow(session));
    }
  }

  function groupHeading(label) {
    const heading = document.createElement("h3");
    heading.className = "session-group";
    heading.textContent = label;
    return heading;
  }

  function empty(message) {
    const node = document.createElement("p");
    node.className = "sessions-empty";
    node.textContent = message;
    return node;
  }

  function actionRow(label, action) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sessions-empty-action";
    button.textContent = label;
    button.addEventListener("click", action);
    return button;
  }

  function sessionRow(session, isArchived = false) {
    const row = document.createElement("article");
    row.className = "session-row";
    if (session.id !== null) row.dataset.sessionId = String(session.id);
    if (session.opening) row.dataset.opening = "true";
    const actions = document.createElement("div");
    actions.className = "session-swipe-actions";
    // Pin sits closest to the card: it is the one non-destructive action here,
    // and the label follows the current state so the same control releases it.
    const pinned = session.pinned === true;
    actions.append(
      iconButton("i-pin", I18n.t(pinned ? "unpin" : "pin"), "pin", () => pinSession(session)),
      iconButton("i-archive", I18n.t(isArchived ? "restore" : "archive"), "archive", () => archiveSession(session)),
      iconButton("i-trash", I18n.t("delete"), "delete", () => openDeleteSheet(session)),
    );

    const card = document.createElement("div");
    card.className = `session-card${session.pinned === true ? " pinned" : ""}`;
    card.tabIndex = 0;
    card.setAttribute("role", "button");
    card.setAttribute("aria-label", session.title || I18n.t("untitledConversation"));
    const title = document.createElement("p");
    title.className = "session-title";
    title.textContent = session.title || I18n.t("untitledConversation");
    // While a query is active a content match shows *what* matched instead of
    // the last message — a hit whose title looks unrelated is confusing
    // otherwise. The snippet node only exists during a search (see snippetFor).
    const snippet = snippetFor(session);
    const preview = snippet || document.createElement("p");
    if (!snippet) {
      preview.className = "session-preview";
      preview.textContent = typeof session.preview === "string" ? session.preview : "";
      preview.hidden = !preview.textContent;
    }
    const meta = document.createElement("div");
    meta.className = "session-meta";
    const turnCount = Number(session.turn_count) || 0;
    const intakeCount = Number(session.voice_intake_count) || 0;
    const count = turnCount === 0 && intakeCount > 0
      ? I18n.plural("voiceMessages", intakeCount)
      : I18n.plural("messages", turnCount);
    meta.append(`${relativeTime(session.started_at)} · ${session.id === null ? I18n.t("presenceConnecting") : count}`);
    if ((session.ended_at === null && !state.ending.has(session.id)) || liveHere(session.id)) {
      const badge = document.createElement("span");
      badge.className = "session-active";
      badge.textContent = I18n.t("active");
      meta.appendChild(badge);
      const end = iconButton("i-end", I18n.t("endConversation"), "end", () => finalizeSession(session));
      end.classList.add("session-end");
      const endLabel = document.createElement("span");
      endLabel.dataset.i18n = "endShort";
      endLabel.textContent = I18n.t("endShort");
      end.append(endLabel);
      meta.appendChild(end);
    }
    card.append(title, preview, meta);
    // The card first, so Tab meets the conversation before what it can do to it.
    row.append(card);
    if (session.opening) {
      card.addEventListener("click", close);
      card.addEventListener("keydown", event => {
        if (event.target === card && (event.key === "Enter" || event.key === " ")) close();
      });
    } else {
      row.append(actions);
      wireCard(card, title, session);
    }
    if (isArchived) row.classList.add("archived");
    return row;
  }

  function iconButton(icon, label, className, action) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = className;
    button.setAttribute("aria-label", label);
    button.appendChild(iconSvg(icon));
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      action();
    });
    return button;
  }

  function iconSvg(id) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.classList.add("icon");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", `#${id}`);
    svg.appendChild(use);
    return svg;
  }

  function wireCard(card, title, session) {
    let startX = 0;
    let deltaX = 0;
    let pointerId = null;
    let longPress = null;
    let suppressClick = false;
    card.addEventListener("click", () => {
      if (suppressClick || card.dataset.renaming) {
        suppressClick = false;
        return;
      }
      close();
      dispatch("therapy:session-open", { sessionId: String(session.id) });
    });
    card.addEventListener("keydown", (event) => {
      // Keys on the card's own End button are that button's, not the card's.
      if (event.target !== card || card.dataset.renaming) return;
      // F2 is the keyboard's rename, where touch has the long press.
      if (event.key === "F2") {
        event.preventDefault();
        startRename(card, title, session);
        return;
      }
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        card.click();
      }
    });
    card.addEventListener("pointerdown", (event) => {
      if (pointerId !== null || event.target.closest(".session-end")) return;
      pointerId = event.pointerId;
      startX = event.clientX;
      deltaX = 0;
      longPress = window.setTimeout(() => startRename(card, title, session), LONG_PRESS_MS);
      try { card.setPointerCapture(event.pointerId); } catch { /* no-op */ }
    });
    card.addEventListener("pointermove", (event) => {
      if (event.pointerId !== pointerId) return;
      deltaX = event.clientX - startX;
      if (Math.abs(deltaX) > 10 && longPress !== null) window.clearTimeout(longPress);
      if (deltaX < 0) card.style.transform = `translateX(${Math.max(-SWIPE_WIDTH_PX, deltaX)}px)`;
    });
    const finish = (event) => {
      if (event.pointerId !== pointerId) return;
      if (longPress !== null) window.clearTimeout(longPress);
      if (deltaX > SWIPE_OPEN_PX) {
        suppressClick = true;
        startRename(card, title, session);
        card.style.transform = "";
      } else if (deltaX < -SWIPE_OPEN_PX) {
        suppressClick = true;
        card.style.transform = `translateX(-${SWIPE_WIDTH_PX}px)`;
      } else {
        card.style.transform = "";
      }
      pointerId = null;
      longPress = null;
    };
    card.addEventListener("pointerup", finish);
    card.addEventListener("pointercancel", finish);
  }

  function startRename(card, title, session) {
    if (card.dataset.renaming) return;
    card.dataset.renaming = "true";
    const input = document.createElement("input");
    input.className = "session-rename-input";
    input.value = session.title || "";
    input.maxLength = 60;
    title.replaceWith(input);
    input.focus();
    input.select();
    let settled = false;
    const finish = async (commit) => {
      if (settled) return;
      settled = true;
      session = state.sessions.find((row) => row.id === session.id) ?? session;
      const value = input.value.trim();
      if (commit && value && value !== session.title) {
        const previous = session.title;
        session.title = value;
        render();
        try {
          const response = await fetch(`/api/sessions/${encodeURIComponent(session.id)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title: value }),
          });
          if (!response.ok) throw new Error(`Request failed (${response.status})`);
          session.title = (await response.json()).title;
        } catch (error) {
          console.error("[session rename failed]", error);
          session.title = previous;
          Toast.show({
            message: I18n.t("renameFailed"), duration: 6000,
            noticeKey: "request-failed:rename",
          });
        }
      }
      delete card.dataset.renaming;
      render();
    };
    input.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== "Escape") return;
      event.preventDefault();
      // The panel's document-level handler is still listening: without this,
      // Escape cancelled the rename *and* cleared the search behind it.
      event.stopPropagation();
      void finish(event.key === "Enter");
    });
    input.addEventListener("blur", () => void finish(true));
  }

  // Optimistic, like rename: the row lifts to the pinned group at once, and the
  // request only ever puts it back. The server echoes what it was sent, so a
  // 200 needs no reconciling — only a refusal has anything to undo.
  async function pinSession(session) {
    const previous = session.pinned === true;
    session.pinned = !previous;
    render();
    try {
      const response = await fetch(`/api/sessions/${encodeURIComponent(session.id)}/pin`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pinned: session.pinned }),
      });
      if (!response.ok) throw new Error(`Request failed (${response.status})`);
    } catch (error) {
      console.error("[session pin failed]", error);
      session.pinned = previous;
      render();
      Toast.show({
        message: I18n.t("requestFailed"), duration: 6000,
        noticeKey: "request-failed:pin",
      });
    }
  }

  function archiveSession(session) {
    const id = String(session.id);
    // A toggle, so the message follows the direction: restoring a conversation
    // must not report it as archived.
    const restoring = state.archived.has(id);
    if (restoring) state.archived.delete(id);
    else state.archived.add(id);
    writeArchived();
    render();
    Toast.show({
      message: I18n.t(restoring ? "conversationRestored" : "conversationArchived"),
      duration: 3000,
    });
  }

  async function openDeleteSheet(session) {
    const choice = await Sheet.open({
      title: I18n.t("deleteConversationQuestion"),
      subtitle: session.title || I18n.t("untitledConversation"),
      options: [
        {
          id: "keep_knowledge",
          label: I18n.t("deleteConversation"),
          description: I18n.t("deleteConversationDesc"),
          tone: "danger",
        },
        {
          id: "remove_derived",
          label: I18n.t("deleteAndForget"),
          description: I18n.t("deleteAndForgetDesc"),
          tone: "danger-hard",
        },
      ],
      cancelLabel: I18n.t("cancel"),
    });
    if (choice === "keep_knowledge") softDelete(session);
    if (choice === "remove_derived") await deleteNow(session, choice);
  }

  function softDelete(session) {
    removeLocal(session);
    Toast.show({
      message: I18n.t("conversationDeleted"),
      undoLabel: I18n.t("undo"),
      duration: 5000,
      onUndo: () => {
        state.sessions.push(session);
        render();
        const activeSheet = window.Sheet?.isOpen?.()
          ? document.querySelector(".sheet:not([hidden])")
          : null;
        if (activeSheet) {
          (
            activeSheet.querySelector(
              ":is(button, input, [tabindex]):not(:disabled, [hidden], [tabindex='-1'])",
            ) || activeSheet
          ).focus();
        } else if (!document.querySelector("dialog:modal") && state.open && !docked()) {
          elements.panel.focus();
        }
      },
      onExpire: () => deleteNow(session, "keep_knowledge", false),
      onError: Toast.reportFailure,
    });
  }

  async function deleteNow(session, mode, remove = true) {
    if (remove) removeLocal(session);
    try {
      const response = await fetch(
        `/api/sessions/${encodeURIComponent(session.id)}?mode=${mode}`,
        { method: "DELETE" },
      );
      if (!response.ok) throw new Error(`Request failed (${response.status})`);
      dispatch("therapy:session-deleted", { sessionId: String(session.id) });
      if (mode === "remove_derived") {
        Toast.show({ message: I18n.t("deletedAndForgotten"), duration: 4000 });
      }
    } catch (error) {
      console.error(`[session delete failed: ${mode}]`, error);
      if (!state.sessions.includes(session)) state.sessions.push(session);
      render();
      Toast.show({
        message: I18n.t("deleteFailed"), duration: 6000,
        noticeKey: "request-failed:delete",
      });
    }
  }

  function removeLocal(session) {
    state.ending.delete(session.id);
    state.sessions = state.sessions.filter((item) => item !== session);
    state.archived.delete(String(session.id));
    writeArchived();
    render();
  }

  async function finalizeSession(session) {
    if (session.opening) {
      if (liveHere(session.id)) dispatch("therapy:session-end-live", { sessionId: session.id });
      return;
    }
    try {
      const response = await fetch(`/api/sessions/${encodeURIComponent(session.id)}/finalize`, {
        method: "POST",
      });
      if (response.status === 409 && peerConnectionId && openSessionId === session.id) {
        dispatch("therapy:session-end-live", { sessionId: String(session.id) });
        return;
      }
      if (!response.ok) throw new Error(`Request failed (${response.status})`);
      state.refreshSequence++;
      elements.list.removeAttribute("aria-busy");
      markEnded(session.id);
      Toast.show({ message: I18n.t("conversationEnded"), duration: 4000 });
    } catch (error) {
      console.error("[session finalize failed]", error);
      Toast.show({
        message: I18n.t("endFailed"), duration: 6000,
        noticeKey: "request-failed:end",
      });
    }
  }

  function relativeTime(value) {
    const date = new Date(value);
    if (!Number.isFinite(date.getTime())) return "";
    const days = dayDifference(date);
    if (days === 0) return date.toLocaleTimeString(I18n.locale(), { hour: "numeric", minute: "2-digit" });
    if (days === 1) return I18n.t("yesterday");
    if (days < 7) return date.toLocaleDateString(I18n.locale(), { weekday: "short" });
    return date.toLocaleDateString(I18n.locale(), { day: "numeric", month: "short" });
  }

  function dateGroup(value) {
    return window.DateGroups.group(value);
  }

  function dayDifference(date) {
    return window.DateGroups.dayDifference(date);
  }

  function newestFirst(a, b) {
    return new Date(b.started_at).getTime() - new Date(a.started_at).getTime();
  }

  // Server ranking first, then recency for anything it has not ranked.
  function byRank(ranked) {
    const place = (session) => {
      const rank = ranked.get(String(session.id));
      return rank === undefined ? Number.MAX_SAFE_INTEGER : rank;
    };
    return (a, b) => place(a) - place(b) || newestFirst(a, b);
  }

  function readArchived() {
    try {
      const value = JSON.parse(window.AccountPrefs?.get(ARCHIVE_KEY) || "[]");
      return new Set(Array.isArray(value) ? value.map(String) : []);
    } catch (error) {
      console.warn("[session archive state unreadable; resetting]", error);
      return new Set();
    }
  }

  function writeArchived() {
    try { window.AccountPrefs.set(ARCHIVE_KEY, JSON.stringify([...state.archived])); }
    catch (error) { console.warn("[session archive state not persisted]", error); }
  }

  function onKeydown(event) {
    const openShortcut = (event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k";
    if (openShortcut) event.preventDefault();
    const nativeModal = document.querySelector("dialog:modal");
    if (nativeModal) return;
    if (openShortcut) {
      void open({ focusSearch: true });
      return;
    }
    // A rail is not a modal: it neither traps Tab nor closes on Escape.
    if (docked()) return;
    if (!state.open) return;
    // Escape unwinds one step at a time: the query first, the panel second.
    // Closing outright discarded a search someone was still reading.
    if (event.key === "Escape") {
      if (!elements.panel.contains(event.target)) return;
      event.preventDefault();
      if (elements.search.value) clearSearch();
      else close();
      return;
    }
    if (event.key !== "Tab") return;
    const focusable = [...elements.panel.querySelectorAll(
      "button:not([disabled]), input:not([disabled]), [tabindex='0']",
    )].filter((node) => !node.hidden);
    if (!focusable.length) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    // Focus starts on the panel itself now (see open()), and that is outside
    // the cycle below — without this, Shift+Tab from it walks out to the page
    // behind the scrim.
    if (event.shiftKey && document.activeElement === elements.panel) {
      event.preventDefault(); last.focus(); return;
    }
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault(); last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault(); first.focus();
    }
  }

  function reducedMotion() {
    return window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true;
  }

  // Above DOCK_QUERY the panel stops being a modal and becomes a standing rail:
  // always present, never trapping or returning focus. Below it, the slide-over
  // is untouched. Only real transitions act, so a resize within one mode never
  // disturbs a slide-over a phone reader has open. `sessions-docked` is set only
  // here, after aria is reconciled, so styles.css never paints a rail that is
  // still marked hidden. `sessions-open` marks an open slide-over and nothing
  // else, so either transition clears it: the rail covers nothing, and a
  // slide-over the narrowing leaves closed is gone (R32).
  function docked() {
    return window.matchMedia?.(DOCK_QUERY).matches === true;
  }

  function reconcileDock() {
    const dock = docked();
    if (dock === state.docked) return;
    state.docked = dock;
    document.documentElement.classList.toggle("sessions-docked", dock);
    document.documentElement.classList.remove("sessions-open");
    if (dock) {
      state.open = true;        // the rail's rows are live with no open step
      state.focusReturn = null; // it never took focus, so it returns none
      elements.scrim.classList.remove("show");
      elements.scrim.hidden = true;
      elements.panel.hidden = false;
      elements.panel.setAttribute("aria-hidden", "false");
      showCurrent();
      void refresh();
    } else {
      state.open = false;
      elements.panel.classList.remove("show");
      elements.scrim.classList.remove("show");
      elements.panel.setAttribute("aria-hidden", "true");
      elements.panel.hidden = true;
      elements.scrim.hidden = true;
    }
  }

  // Pointer, not width: a narrow desktop window has no virtual keyboard to
  // raise, and a large tablet very much does.
  function finePointer() {
    return window.matchMedia?.("(pointer: fine)").matches === true;
  }

  function dispatch(name, detail) {
    document.dispatchEvent(new CustomEvent(name, { detail }));
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else init();
})();
