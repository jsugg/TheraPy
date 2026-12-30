(() => {
  "use strict";

  const LABELS = {
    voice_timing: { quick: "voiceQuick", normal: "voiceNormal", patient: "voicePatient", extra_patient: "voiceExtraPatient" },
    voice_speed: { "0.85": "voiceSlow", "1": "voiceNormal", "1.15": "voiceFast" },
    reading_comfort: { normal: "voiceNormal", spacious: "readingSpacious" },
    memory_search: { off: "soundOff", on: "soundOn" },
  };
  // The order a sheet lists them in. An object lists "1" before "0.85", and On comes first everywhere else.
  const ORDER = { voice_speed: ["0.85", "1", "1.15"], memory_search: ["on", "off"] };
  const controls = [
    { id: "voice", field: "voice_timing", label: "voiceTiming", description: "voiceTimingDesc" },
    { id: "voice-speed", field: "voice_speed", label: "voiceSpeed" },
    { id: "reading-comfort", field: "reading_comfort", label: "readingComfort", about: "readingComfortDesc" },
    { id: "memory-search", field: "memory_search", label: "memorySearch", description: "memorySearchDesc" },
  ];
  const FIXED = {
    voice_speed: { value: "voiceNormal", description: "voiceSpeedUnavailable" },
    memory_search: { value: "soundOff", description: "memorySearchUnavailable" },
  };
  const extensions = new Map();
  let preferences = { voice_speed: 1, reading_comfort: "normal", memory_search: "off" };
  const supported = { voice_speed: true, memory_search: true };
  let revision = 0;
  const saveTurns = new Map();
  // What the server last held for a setting whose saves are still out.
  const settled = new Map();

  // Navigation stack and browser history controller for the More menu.
  // Depth 0 = chat, depth 1 = More sheet, depth 2 = sub-sheet, workspace, or dialog opened from More.
  const NAV_KEY = "__therapyMoreNav";
  let navRun = 0;
  let desiredDepth = 0;
  let historyDepth = 0;
  let unwindingTo = null;
  let navHash = "";
  let navHistoryLength = 0;
  let sessionRun = 0;
  let menuOpener = null;
  let menuFocusReturn = null;
  let menuSheetOpen = false;
  let lastItemId = null;
  let launching = false;
  let sectionClaimed = false;
  let activeSection = null;
  let returning = false;
  const popHandlers = { 1: null, 2: null };
  // Depth 3: a screen opened from inside a section that More opened. Back leaves it first.
  let inner = null;

  function makeNavState(depth) {
    const base = history.state && typeof history.state === "object" ? { ...history.state } : {};
    base[NAV_KEY] = { run: navRun, depth };
    return base;
  }

  function readLandedDepth(state) {
    const tag = state && typeof state === "object" ? state[NAV_KEY] : null;
    if (!tag || tag.run !== navRun) return 0;
    return tag.depth === 1 || tag.depth === 2 || tag.depth === 3 ? tag.depth : 0;
  }

  function syncHistory() {
    if (unwindingTo !== null) return;
    while (historyDepth < desiredDepth) {
      const next = historyDepth + 1;
      try {
        history.pushState(makeNavState(next), "");
        historyDepth = next;
        navHash = location.hash;
        navHistoryLength = history.length;
      } catch {
        break;
      }
    }
    if (historyDepth > desiredDepth) {
      const delta = desiredDepth - historyDepth;
      unwindingTo = desiredDepth;
      try {
        history.go(delta);
      } catch {
        unwindingTo = null;
        historyDepth = desiredDepth;
      }
    }
  }

  function setDesiredDepth(depth) {
    if (depth > 0 && desiredDepth === 0 && historyDepth === 0 && unwindingTo === null) {
      navRun += 1;
    }
    if (depth < 3) inner = null;
    desiredDepth = depth;
    syncHistory();
  }

  function pushInner(onBack) {
    if (typeof onBack !== "function" || desiredDepth !== 2) return null;
    setDesiredDepth(3);
    inner = onBack;
    // For the screen's own Back: the same step, taken without the browser's.
    return () => { if (desiredDepth === 3) setDesiredDepth(2); };
  }

  function handleUserBack(landedDepth) {
    let previous = desiredDepth;
    desiredDepth = landedDepth;
    if (previous === 3) {
      const leave = inner;
      inner = null;
      leave?.();
      if (landedDepth === 2) return;
      previous = 2;
    }
    if (previous === 2 && landedDepth === 1) {
      const handler = popHandlers[2];
      if (handler) handler({ fromPopstate: true, exitAll: false });
      else reopenMoreMenu();
      return;
    }
    if (previous === 2 && landedDepth === 0) {
      const handler = popHandlers[2];
      sessionRun = 0;
      launching = false;
      popHandlers[1] = null;
      popHandlers[2] = null;
      if (handler) handler({ fromPopstate: true, exitAll: true });
      restoreMenuFocus();
      return;
    }
    if (previous === 1 && landedDepth === 0) {
      const handler = popHandlers[1];
      sessionRun = 0;
      launching = false;
      menuSheetOpen = false;
      popHandlers[1] = null;
      popHandlers[2] = null;
      if (handler) handler({ fromPopstate: true });
      restoreMenuFocus();
    }
  }

  window.addEventListener("popstate", (event) => {
    const landedDepth = readLandedDepth(event.state);
    if (unwindingTo !== null) {
      const expected = unwindingTo;
      unwindingTo = null;
      historyDepth = landedDepth;
      if (landedDepth < expected) {
        handleUserBack(landedDepth);
        return;
      }
      if (landedDepth === 0 && desiredDepth > 0) navRun += 1;
      syncHistory();
      return;
    }
    // Setting location.hash while a More dialog is open pushes a new history entry
    // and fires popstate with state === null. That is a forward in-page route, not
    // browser Back: keep the dialog open and detach history unwinding so closing it
    // does not pop the new hash entry.
    if (
      desiredDepth > 0
      && landedDepth === 0
      && location.hash !== navHash
      && (history.length > navHistoryLength || event.state === null)
    ) {
      navRun += 1;
      desiredDepth = 0;
      historyDepth = 0;
      navHash = location.hash;
      navHistoryLength = history.length;
      popHandlers[1] = null;
      popHandlers[2] = null;
      return;
    }
    if (desiredDepth > 0 && landedDepth < desiredDepth) {
      historyDepth = landedDepth;
      handleUserBack(landedDepth);
      return;
    }
    historyDepth = landedDepth;
  });

  document.addEventListener("therapy:ui-language", () => {
    const text = window.I18n?.t?.("back");
    if (!text) return;
    for (const label of document.querySelectorAll("[data-more-back] .more-back-label")) {
      label.textContent = text;
    }
  });

  function restoreMenuFocus() {
    if (window.Sheet?.isOpen?.() || document.querySelector("dialog:modal")) return;
    const active = document.activeElement;
    if (active && active !== document.body && active !== document.documentElement) return;
    const target = menuFocusReturn;
    if (
      target instanceof HTMLElement
      && document.contains(target)
      && !target.closest("[hidden], [inert]")
      && target.getClientRects().length > 0
    ) {
      target.focus();
    }
  }

  function openedFromMore() {
    return Boolean(sessionRun > 0 && (launching || activeSection !== null));
  }

  function setMenuOpener(opener, focusReturn = null) {
    menuOpener = typeof opener === "function" ? opener : null;
    if (focusReturn instanceof HTMLElement) menuFocusReturn = focusReturn;
  }

  function beginMenu({ returning: isReturning = false, focusReturn = null } = {}) {
    if (menuSheetOpen) return 0;
    if (focusReturn instanceof HTMLElement) menuFocusReturn = focusReturn;
    if (activeSection) {
      activeSection.settled = true;
      activeSection.cleanup?.();
      activeSection = null;
    }
    launching = false;
    sectionClaimed = false;
    popHandlers[2] = null;
    if (!isReturning || sessionRun === 0) {
      sessionRun += 1;
    }
    menuSheetOpen = true;
    popHandlers[1] = () => {
      window.Sheet?.close?.();
    };
    setDesiredDepth(1);
    return sessionRun;
  }

  function endMenuSheet() {
    menuSheetOpen = false;
    popHandlers[1] = null;
  }

  function canReopen(run) {
    return run > 0 && run === sessionRun && desiredDepth > 0;
  }

  function reopenMoreMenu(focusId = lastItemId) {
    if (!menuOpener || sessionRun === 0) return;
    setDesiredDepth(1);
    void menuOpener({ focusId, returning: true });
  }

  function popToMoreDepth() {
    if (activeSection) {
      activeSection.settled = true;
      activeSection.cleanup?.();
      activeSection = null;
    }
    launching = false;
    sectionClaimed = false;
    popHandlers[2] = null;
    if (sessionRun > 0 && desiredDepth > 1) {
      setDesiredDepth(1);
    }
  }

  function pushLevel(closeFn, { cleanup = null, autoReopenOnPop = true } = {}) {
    if (typeof closeFn !== "function") throw new TypeError("Invalid More navigation close handler");
    if (!openedFromMore()) return () => {};
    if (activeSection) {
      activeSection.settled = true;
      activeSection.cleanup?.();
    }
    const section = {
      run: sessionRun,
      close: closeFn,
      cleanup: typeof cleanup === "function" ? cleanup : null,
      settled: false,
    };
    activeSection = section;
    sectionClaimed = true;
    launching = false;

    popHandlers[2] = ({ exitAll = false } = {}) => {
      if (section.settled) return;
      section.settled = true;
      if (activeSection === section) activeSection = null;
      popHandlers[2] = null;
      section.cleanup?.();
      returning = !exitAll;
      try {
        section.close({ exitAll, fromPopstate: true });
      } finally {
        returning = false;
      }
      if (!exitAll && autoReopenOnPop && sessionRun === section.run) {
        reopenMoreMenu();
      }
    };

    setDesiredDepth(2);

    return () => {
      if (section.settled) return;
      section.settled = true;
      section.cleanup?.();
      if (activeSection !== section || sessionRun !== section.run) return;
      activeSection = null;
      popHandlers[2] = null;
      if (!returning) exit();
    };
  }

  function returnToMore() {
    if (sessionRun === 0) return;
    const section = activeSection;
    if (section && !section.settled) {
      section.settled = true;
      activeSection = null;
      popHandlers[2] = null;
      section.cleanup?.();
      returning = true;
      try {
        section.close({ exitAll: false, fromPopstate: false });
      } finally {
        returning = false;
      }
    } else {
      launching = false;
      sectionClaimed = false;
      popHandlers[2] = null;
    }
    reopenMoreMenu();
  }

  function exit({ unwindHistory = true } = {}) {
    if (activeSection) {
      activeSection.settled = true;
      activeSection.cleanup?.();
      activeSection = null;
    }
    sessionRun = 0;
    launching = false;
    sectionClaimed = false;
    menuSheetOpen = false;
    popHandlers[1] = null;
    popHandlers[2] = null;
    if (unwindHistory) {
      setDesiredDepth(0);
    } else {
      desiredDepth = 0;
    }
    restoreMenuFocus();
  }

  function buildBackButton() {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "more-back-btn";
    button.dataset.moreBack = "";
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "icon");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", "#i-back");
    svg.appendChild(use);
    const label = document.createElement("span");
    label.className = "more-back-label";
    label.textContent = window.I18n?.t?.("back") || "Back";
    button.append(svg, label);
    return button;
  }

  function attachBack(target, options = {}) {
    if (!(target instanceof Element)) return null;
    const dialog = target instanceof HTMLDialogElement
      ? target
      : (options.dialog instanceof HTMLDialogElement ? options.dialog : target.closest("dialog"));
    const header = options.header instanceof Element
      ? options.header
      : (target.tagName === "HEADER" ? target : target.querySelector("header") || target);
    for (const stale of header.querySelectorAll("[data-more-back]")) stale.remove();
    if (!openedFromMore()) return null;

    const button = buildBackButton();
    if (options.before instanceof Node && options.before.parentNode === header) {
      header.insertBefore(button, options.before);
    } else if (options.after instanceof Node && options.after.parentNode === header) {
      header.insertBefore(button, options.after.nextSibling);
    } else {
      header.prepend(button);
    }

    const closeSection = () => {
      if (typeof options.onBack === "function") options.onBack();
      else if (typeof options.close === "function") options.close();
      else if (dialog instanceof HTMLDialogElement && dialog.open) dialog.close();
    };

    const exitLevel = pushLevel(closeSection, {
      cleanup: () => button.remove(),
    });
    button.addEventListener("click", () => returnToMore());

    if (dialog instanceof HTMLDialogElement) {
      dialog.addEventListener("close", () => {
        button.remove();
        exitLevel();
      }, { once: true });
    }
    return button;
  }

  async function openSectionSheet(config, options = {}) {
    const fromMore = openedFromMore();
    const sheetConfig = fromMore && !Object.hasOwn(config, "backLabel")
      // Back goes up a level; the bottom button leaves, and says so as the menu's own does.
      ? { ...config, backLabel: window.I18n?.t?.("back") || "Back", backId: window.Sheet?.BACK,
        cancelLabel: window.I18n?.t?.("close") || config.cancelLabel }
      : config;
    const sheetOptions = fromMore && !Object.hasOwn(options, "focusReturn") && menuFocusReturn
      ? { ...options, focusReturn: menuFocusReturn }
      : options;
    let exitLevel = null;
    if (fromMore) {
      exitLevel = pushLevel(({ exitAll = false } = {}) => {
        if (exitAll) window.Sheet?.close?.();
        else window.Sheet?.back?.();
      }, { autoReopenOnPop: false });
    }
    const choice = await window.Sheet.open(sheetConfig, sheetOptions);
    if (!fromMore) return { choice, outcome: choice === null ? "cancel" : "selected" };
    if (choice === null) {
      exitLevel?.();
      return { choice: null, outcome: "cancel" };
    }
    popToMoreDepth();
    const isBack = choice === (sheetConfig.backId ?? window.Sheet?.BACK);
    return { choice: isBack ? null : choice, outcome: isBack ? "back" : "selected" };
  }

  async function launchSection(itemId, action, { isSubSheet = false } = {}) {
    const run = sessionRun;
    lastItemId = itemId;
    launching = true;
    sectionClaimed = false;
    try {
      const result = await action();
      if (isSubSheet) {
        if (result !== "cancel" && canReopen(run)) {
          reopenMoreMenu(itemId);
        }
        return result;
      }
      await Promise.resolve();
      if (run === sessionRun && !sectionClaimed) {
        launching = false;
        exit();
      }
      return result;
    } catch (error) {
      if (run === sessionRun && !sectionClaimed) {
        launching = false;
        exit();
      }
      throw error;
    }
  }

  function notifySectionClosed() {
    if (returning) return;
    if (activeSection && !activeSection.settled) {
      activeSection.settled = true;
      activeSection.cleanup?.();
      activeSection = null;
      popHandlers[2] = null;
      exit();
    }
  }

  function accept(data, version = revision) {
    if (version !== revision || !data) return;
    apply(data);
  }

  function apply(data) {
    for (const [field, labels] of Object.entries(LABELS)) {
      if (Object.hasOwn(labels, data[field])) preferences[field] = data[field];
    }
    if (typeof data.tts_speed_supported === "boolean") supported.voice_speed = data.tts_speed_supported;
    if (typeof data.memory_search_supported === "boolean") supported.memory_search = data.memory_search_supported;
    if (preferences.voice_timing && window.VoiceDock?.endpoint() !== preferences.voice_timing) {
      window.VoiceDock?.setEndpoint(preferences.voice_timing);
    }
    document.documentElement.dataset.readingComfort = preferences.reading_comfort;
  }

  async function load(api) {
    const version = revision;
    try {
      accept(await api("/api/preferences"), version);
    } catch { /* Use the current settings while offline. */ }
  }

  function selected(field) {
    return field === "voice_timing" ? window.VoiceDock?.endpoint() || "normal" : preferences[field];
  }

  function rows(group, { switches = false } = {}) {
    return controls.map(({ id, field, label, description }) => {
      if (supported[field] === false) {
        return {
          id, group, label: I18n.t(label), description: I18n.t(FIXED[field].description),
          value: I18n.t(FIXED[field].value), disabled: true,
        };
      }
      return {
        id, group, label: I18n.t(label),
        ...(description ? { description: I18n.t(description) } : {}),
        // A choice of on or off is a switch in its row, for a caller that can draw one.
        ...(switches && field === "memory_search"
          ? { on: selected(field) === "on" }
          : { value: I18n.t(LABELS[field][selected(field)]) }),
      };
    });
  }

  function registerMoreItem({ id, label, description, group, available, onSelect }) {
    if (typeof id !== "string" || !id || extensions.has(id) || typeof onSelect !== "function") {
      throw new TypeError("Invalid More menu item");
    }
    const rowId = `extension:${id}`;
    extensions.set(id, { id: rowId, label, description, group, available, onSelect });
    return () => extensions.delete(id);
  }

  function extensionRows() {
    return [...extensions.values()].filter((item) => item.available?.() !== false).map((item) => ({
      id: item.id,
      label: I18n.t(item.label),
      ...(item.description ? { description: I18n.t(item.description) } : {}),
      ...(item.group ? { group: I18n.t(item.group) } : {}),
    }));
  }

  function isControl(id) {
    return controls.some((entry) => entry.id === id);
  }

  async function choose(id, api) {
    if (typeof id === "string" && id.startsWith("extension:")) {
      await extensions.get(id.slice("extension:".length))?.onSelect();
      return "extension";
    }
    const control = controls.find((entry) => entry.id === id);
    if (!control) return "cancel";
    const { field, label } = control;
    // `about` is said in the sheet only: the menu row has no line to spare for it.
    const description = control.description || control.about;
    if (supported[field] === false) return "back";
    const current = String(selected(field));
    const { choice, outcome } = await openSectionSheet({
      title: I18n.t(label),
      ...(description ? { subtitle: I18n.t(description) } : {}),
      options: (ORDER[field] || Object.keys(LABELS[field])).map((value) => [value, LABELS[field][value]]).map(([value, key]) => ({
        id: value, label: I18n.t(key), selected: value === current,
        ...(field === "voice_timing" ? { description: I18n.t(key + "Desc") } : {}),
      })),
      cancelLabel: I18n.t("cancel"),
    });
    if (outcome !== "selected" || choice === null) return outcome;
    if (choice === current) return "selected";
    if (supported[field] === false) return "selected";
    save(id, field, choice, current, api);
    return "selected";
  }

  // The menu shows the new value at once; the save follows, and a failed one puts the old value back.
  function save(id, field, choice, current, api) {
    const version = ++revision;
    // Which save of this one setting is the newest: its failure is undone whatever else is saving.
    const turn = (saveTurns.get(field) || 0) + 1;
    saveTurns.set(field, turn);
    const number = (value) => (field === "voice_speed" ? Number(value) : value);
    if (!settled.has(field)) settled.set(field, number(current));
    accept({ [field]: number(choice) }, version);
    const newest = () => saveTurns.get(field) === turn;
    void api("/api/preferences", {
      method: "PATCH", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ [field]: number(choice) }),
    }).then((data) => {
      // An answer speaks for the setting it saved: its copy of the others may predate their own saves.
      if (data && Object.hasOwn(data, field)) {
        if (newest()) apply({ [field]: data[field] });
        else if (settled.has(field)) settled.set(field, data[field]);
      }
      if (newest()) settled.delete(field);
      if (field === "voice_timing") document.dispatchEvent(new Event("therapy:voice-timing"));
    }, () => {
      if (newest()) {
        apply({ [field]: settled.get(field) });
        settled.delete(field);
      }
      Toast.show({ message: I18n.t("requestFailed"), duration: 6000, noticeKey: "request-failed" });
      const row = menuSheetOpen && document.querySelector(`.sheet.show .opt[data-id="${id}"]`);
      if (!row) return;
      if (row.getAttribute("role") === "switch") row.setAttribute("aria-checked", String(selected(field) === "on"));
      else if (row.querySelector(".ov")) row.querySelector(".ov").textContent = I18n.t(LABELS[field][selected(field)]);
    });
  }

  function flip(id, api) {
    const { field } = controls.find((entry) => entry.id === id);
    const current = selected(field);
    save(id, field, current === "on" ? "off" : "on", current, api);
    return selected(field) === "on";
  }

  window.TherapyMore = Object.freeze({
    registerItem: registerMoreItem,
    openedFromMore,
    isFromMore: openedFromMore,
    pushLevel,
    pushInner,
    returnToMore,
    attachBack,
    openSectionSheet,
    exit,
    setMenuOpener,
    beginMenu,
    endMenuSheet,
    launchSection,
    notifySectionClosed,
  });
  window.ConversationSettings = Object.freeze({
    accept, load, rows, extensionRows, choose, flip, isControl, revision: () => revision,
  });
})();
