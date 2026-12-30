(() => {
  "use strict";

  const FOCUSABLE_SELECTOR = [
    "a[href]",
    "button:not([disabled])",
    "input:not([disabled])",
    "select:not([disabled])",
    "textarea:not([disabled])",
    "[contenteditable='true']",
    "[tabindex]",
  ].join(",");

  const BACK = "__sheet_back__";
  const elements = {
    layer: null,
    scrim: null,
    sheet: null,
    grab: null,
    back: null,
    backLabel: null,
    title: null,
    subtitle: null,
  };
  const state = {
    current: null,
    cancelHide: null,
    drag: null,
  };
  const pending = [];

  window.Sheet = Object.freeze({ open, text: requestText, close, back, isOpen, keepDialogFocus, BACK });
  document.addEventListener("close", (event) => {
    if (event.target instanceof HTMLDialogElement) queueMicrotask(showNext);
  }, true);
  document.addEventListener("therapy:uncovered", showNext);

  async function requestText(config, options) {
    if (!config || typeof config !== "object") throw new TypeError("Invalid prompt config");
    const input = {
      label: config.label,
      value: config.value || "",
      multiline: config.multiline === true,
    };
    if (Number.isInteger(config.maxLength)) input.maxLength = config.maxLength;
    if (config.readOnly === true) input.readOnly = true;
    if (typeof config.expect === "string") input.expect = config.expect;
    return enqueue({
      title: config.title,
      subtitle: config.subtitle || "",
      input,
      options: [{ id: "save", label: config.saveLabel }],
      cancelLabel: config.cancelLabel,
    }, options, (choice) => (
      choice === "save" ? elements.sheet.querySelector("[data-sheet-input]").value.trim() : null
    ));
  }

  function open(config, options) {
    return enqueue(config, options, choice => choice);
  }

  function enqueue(config, { overCrisis = false, focusReturn = null, focusId = null } = {}, readResult) {
    return new Promise((resolve) => {
      validateConfig(config);
      const entry = { config, overCrisis, focusReturn, focusId, readResult, resolve };
      if (overCrisis) pending.unshift(entry);
      else pending.push(entry);
      showNext();
    });
  }

  function showNext() {
    const entry = pending[0];
    if (!entry || (state.current && (!entry.overCrisis || entry.focusReturn))) return;
    const modals = [...document.querySelectorAll("dialog:modal")];
    const crisis = modals.find(modal => modal.id === "crisis-resources");
    if (modals.some(modal => modal !== elements.layer && (modal !== crisis || !entry.overCrisis))) return;

    pending.shift();
    if (state.current) {
      const displaced = state.current;
      const field = elements.sheet.querySelector("[data-sheet-input]");
      displaced.draft = field?.value;
      displaced.focusIndex = focusableElements().indexOf(document.activeElement);
      beginClose();
      pending.unshift(displaced);
    }

    ensureElements();
    cancelPendingHide();
    resetDrag();
    entry.focusReturn ??= document.activeElement;
    buildContent(entry.config);
    // One element shows every sheet in turn; the next one starts at its title.
    elements.sheet.scrollTop = 0;
    elements.sheet.classList.remove("scrolled");
    state.current = entry;

    elements.scrim.hidden = false;
    elements.sheet.hidden = false;
    document.documentElement.classList.add("sheet-open");
    document.addEventListener("keydown", handleKeydown);
    elements.scrim.classList.add("show");
    elements.sheet.classList.add("show");
    snapAboveCancel();
    markScroll();
    if (crisis) showAboveCrisis();
    const field = elements.sheet.querySelector("[data-sheet-input]");
    if (field && entry.draft !== undefined) {
      field.value = entry.draft;
      field.dispatchEvent(new Event("input"));
    }
    const focusedOption = entry.focusId ? optionById(entry.focusId) : null;
    (focusableElements()[entry.focusIndex] || field || focusedOption || firstOption())?.focus();
  }

  // A long sheet is cut by its pinned Cancel. The sheet ends a little shorter
  // where needed so every row above the cut shows whole and the next one only
  // peeks, the way a native list says it scrolls.
  function snapAboveCancel() {
    const sheet = elements.sheet;
    sheet.style.maxHeight = "";
    sheet.classList.toggle("scrolls", sheet.scrollHeight > sheet.clientHeight);
    const cancel = sheet.querySelector(".opt.ghost");
    if (!cancel || !sheet.classList.contains("scrolls")) return;
    const edge = cancel.getBoundingClientRect().top;
    // A group's first row carries its heading with it.
    const lead = (row) => {
      const label = row.parentElement.firstElementChild === row
        ? row.parentElement.previousElementSibling : null;
      return label?.classList.contains("opt-group-label") ? label : null;
    };
    const cut = [...sheet.querySelectorAll(".opt:not(.ghost)")]
      .find((row) => row.getBoundingClientRect().bottom > edge + 0.5);
    // On a screen too short for even one row, keep the cut rather than hide it.
    if (!cut || cut === sheet.querySelector(".opt:not(.ghost)")) return;
    // A row's ground can peek; a heading's letters cannot, so a heading goes under whole.
    // The mark above Cancel is what says there is more, so no row is given up to say it.
    const label = lead(cut);
    const peek = label ? 0 : 10;
    const top = (label || cut).getBoundingClientRect().top;
    // Shortening the sheet moves its rows down against Cancel by the same amount.
    if (top < edge - peek) sheet.style.maxHeight = `${sheet.offsetHeight - (edge - peek - top)}px`;
  }

  // The height was measured for the screen as it was: a phone turned on its side measures again.
  window.addEventListener("resize", () => {
    if (!state.current) return;
    snapAboveCancel();
    markScroll();
  });

  // Whether rows have passed under the title, and whether any are left under Cancel.
  function markScroll() {
    const sheet = elements.sheet;
    sheet.classList.toggle("scrolled", sheet.scrollTop > 0);
    sheet.classList.toggle("at-end", sheet.scrollTop + sheet.clientHeight >= sheet.scrollHeight - 2);
    const cancel = sheet.querySelector(".opt.ghost");
    // The mark rides on Cancel's top edge, wherever a language or a safe area puts it.
    const more = sheet.querySelector(".sheet-more");
    if (cancel && more && !sheet.classList.contains("at-end")) {
      const up = sheet.getBoundingClientRect().bottom - cancel.getBoundingClientRect().top;
      sheet.style.setProperty("--cancel-top", `${up}px`);
      // Where the browser measures a sticky offset from differs with scroll padding: correct by what is seen.
      const mark = more.getBoundingClientRect();
      const off = mark.bottom - cancel.getBoundingClientRect().top;
      if (Math.abs(off) > 0.5) sheet.style.setProperty("--cancel-top", `${up + off}px`);
    }
  }

  function showAboveCrisis() {
    if (!elements.layer) {
      const layer = document.createElement("dialog");
      layer.className = "sheet-layer";
      layer.setAttribute("aria-labelledby", "sheet-title");
      layer.addEventListener("cancel", (event) => {
        event.preventDefault();
        close();
      });
      document.body.append(layer);
      elements.layer = layer;
    }
    elements.sheet.removeAttribute("role");
    elements.sheet.removeAttribute("aria-modal");
    elements.layer.append(elements.scrim, elements.sheet);
    elements.layer.showModal();
  }

  function close() {
    settle(null);
  }

  function back() {
    const current = state.current;
    if (!current) return;
    if (Object.hasOwn(current.config, "backLabel")) {
      settle(current.config.backId ?? BACK);
      return;
    }
    settle(null);
  }

  function isOpen() {
    return Boolean(state.current);
  }

  function validateConfig(config) {
    if (!config || typeof config !== "object") throw new TypeError("Invalid sheet config");
    if (typeof config.title !== "string") throw new TypeError("Invalid sheet title");
    if (Object.hasOwn(config, "subtitle") && typeof config.subtitle !== "string") {
      throw new TypeError("Invalid sheet subtitle");
    }
    if (!Array.isArray(config.options) || config.options.length === 0) {
      throw new TypeError("Invalid sheet options");
    }
    if (typeof config.cancelLabel !== "string") throw new TypeError("Invalid sheet cancel label");
    if (Object.hasOwn(config, "cancelId") && typeof config.cancelId !== "string") {
      throw new TypeError("Invalid sheet cancel identity");
    }
    if (Object.hasOwn(config, "backLabel") && typeof config.backLabel !== "string") {
      throw new TypeError("Invalid sheet back label");
    }
    if (Object.hasOwn(config, "backId") && typeof config.backId !== "string") {
      throw new TypeError("Invalid sheet back identity");
    }
    if (Object.hasOwn(config, "input")) {
      const input = config.input;
      if (!input || typeof input !== "object" || typeof input.label !== "string") {
        throw new TypeError("Invalid sheet input");
      }
      if (typeof input.value !== "string") throw new TypeError("Invalid sheet input value");
      if (
        Object.hasOwn(input, "maxLength")
        && (!Number.isInteger(input.maxLength) || input.maxLength < 1)
      ) throw new TypeError("Invalid sheet input length");
    }

    for (const option of config.options) {
      if (!option || typeof option !== "object") throw new TypeError("Invalid sheet option");
      if (typeof option.id !== "string" || typeof option.label !== "string") {
        throw new TypeError("Invalid sheet option identity");
      }
      for (const key of ["description", "tone", "avatar", "avatarFallback", "group", "badge"]) {
        if (Object.hasOwn(option, key) && typeof option[key] !== "string") {
          throw new TypeError(`Invalid sheet option ${key}`);
        }
      }
      if (Object.hasOwn(option, "selected") && typeof option.selected !== "boolean") {
        throw new TypeError("Invalid sheet option selection");
      }
      if (Object.hasOwn(option, "disabled") && typeof option.disabled !== "boolean") {
        throw new TypeError("Invalid sheet option state");
      }
      if (Object.hasOwn(option, "toggle") && typeof option.toggle !== "function") {
        throw new TypeError("Invalid sheet option switch");
      }
    }
  }

  function ensureElements() {
    if (elements.sheet) return;

    const scrim = document.createElement("div");
    scrim.className = "scrim";
    scrim.dataset.sheetScrim = "";
    scrim.hidden = true;

    const sheet = document.createElement("div");
    sheet.className = "sheet";
    sheet.setAttribute("role", "dialog");
    sheet.setAttribute("aria-modal", "true");
    sheet.setAttribute("aria-labelledby", "sheet-title");
    sheet.hidden = true;

    const grab = document.createElement("div");
    grab.className = "grab";
    grab.setAttribute("aria-hidden", "true");

    const backButton = document.createElement("button");
    backButton.type = "button";
    backButton.className = "more-back-btn sheet-back";
    backButton.dataset.moreBack = "";
    backButton.hidden = true;
    const backIcon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    backIcon.setAttribute("class", "icon");
    backIcon.setAttribute("aria-hidden", "true");
    const backUse = document.createElementNS("http://www.w3.org/2000/svg", "use");
    backUse.setAttribute("href", "#i-back");
    backIcon.appendChild(backUse);
    const backLabel = document.createElement("span");
    backLabel.className = "more-back-label";
    backButton.append(backIcon, backLabel);
    backButton.addEventListener("click", back);

    const title = document.createElement("h3");
    title.id = "sheet-title";

    const subtitle = document.createElement("p");
    subtitle.className = "sub";
    subtitle.hidden = true;

    // The handle, Back and the title stay put while a long sheet scrolls under them.
    const head = document.createElement("div");
    head.className = "sheet-head";
    head.append(grab, backButton, title);
    sheet.append(head, subtitle);
    document.body.append(scrim, sheet);

    elements.scrim = scrim;
    elements.sheet = sheet;
    elements.head = head;
    elements.grab = grab;
    elements.back = backButton;
    elements.backLabel = backLabel;
    elements.title = title;
    elements.subtitle = subtitle;

    scrim.addEventListener("click", close);
    sheet.addEventListener("scroll", markScroll, { passive: true });
    if ("PointerEvent" in window) setupSwipe();
  }

  function buildContent(config) {
    for (const child of [...elements.sheet.children]) {
      if (child !== elements.head && child !== elements.subtitle) child.remove();
    }

    const hasBack = Object.hasOwn(config, "backLabel") && config.backLabel.length > 0;
    elements.backLabel.textContent = hasBack ? config.backLabel : "";
    elements.back.hidden = !hasBack;

    elements.title.textContent = config.title;
    const hasSubtitle = Object.hasOwn(config, "subtitle");
    elements.subtitle.textContent = hasSubtitle ? config.subtitle : "";
    elements.subtitle.hidden = !hasSubtitle;

    if (Object.hasOwn(config, "input")) {
      elements.sheet.appendChild(buildInput(config.input));
    }

    const radioOptions = config.options.some((option) => Object.hasOwn(option, "selected"));
    // Options that name a group share one rounded block, headed by the group's
    // name when it has one; the rest stand alone as before.
    let group = null;
    // Groups share one box of their own, which a wide screen lays out in columns.
    let groups = null;
    // One answer out of several is a radio group, named by the sheet's title.
    let choices = null;
    if (radioOptions) {
      choices = document.createElement("div");
      choices.setAttribute("role", "radiogroup");
      choices.setAttribute("aria-labelledby", "sheet-title");
      elements.sheet.appendChild(choices);
    }
    for (const option of config.options) {
      const button = buildOption(option, radioOptions);
      if (!Object.hasOwn(option, "group")) {
        (choices || elements.sheet).appendChild(button);
        group = null;
        groups = null;
        continue;
      }
      if (!group || group.dataset.group !== option.group) {
        if (!groups) {
          groups = document.createElement("div");
          groups.className = "opt-groups";
          elements.sheet.appendChild(groups);
        }
        group = document.createElement("div");
        group.className = "opt-group";
        group.dataset.group = option.group;
        group.setAttribute("role", "group");
        if (option.group) {
          const label = document.createElement("p");
          label.className = "opt-group-label";
          label.textContent = option.group;
          label.setAttribute("aria-hidden", "true");
          group.setAttribute("aria-label", option.group);
          groups.appendChild(label);
        }
        groups.appendChild(group);
      }
      group.appendChild(button);
    }
    // With no answer chosen yet, Tab still has to land in the group: on its first answer.
    if (radioOptions && !elements.sheet.querySelector('[role="radio"][tabindex="0"]')) {
      const first = elements.sheet.querySelector('[role="radio"]:not([aria-disabled="true"])');
      if (first) first.tabIndex = 0;
    }

    // A typed confirmation: its action stays off until the words match, however they are cased.
    const expected = config.input?.expect;
    if (expected) {
      const field = elements.sheet.querySelector("[data-sheet-input]");
      const save = elements.sheet.querySelector('.opt[data-id="save"]');
      const sync = () => save.setAttribute("aria-disabled", String(
        field.value.trim().toLocaleUpperCase() !== expected.toLocaleUpperCase(),
      ));
      field.addEventListener("input", sync);
      field.placeholder = expected;
      sync();
    }

    // What says there is more below, as a control of its own: pressing it shows the next rows.
    const more = document.createElement("button");
    more.type = "button";
    more.className = "sheet-more";
    more.tabIndex = -1;
    more.setAttribute("aria-label", window.I18n?.t?.("moreBelow") || "Show more");
    more.addEventListener("click", () => {
      elements.sheet.scrollBy({
        top: elements.sheet.clientHeight * 0.6,
        behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
      });
    });
    elements.sheet.appendChild(more);

    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.className = "opt ghost";
    cancel.textContent = config.cancelLabel;
    cancel.addEventListener("click", () => settle(config.cancelId ?? null));
    elements.sheet.appendChild(cancel);
  }

  function buildInput(config) {
    const label = document.createElement("label");
    label.className = "sheet-input";
    const text = document.createElement("span");
    text.textContent = config.label;
    const input = document.createElement(config.multiline ? "textarea" : "input");
    input.dataset.sheetInput = "";
    input.value = config.value;
    if (config.maxLength) input.maxLength = config.maxLength;
    if (config.readOnly) input.readOnly = true;
    if (!config.multiline) input.type = "text";
    label.append(text, input);
    return label;
  }

  function buildOption(option, radioOptions) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "opt";
    button.dataset.id = option.id;
    if (option.disabled === true) button.setAttribute("aria-disabled", "true");

    if (option.tone === "danger") button.classList.add("danger");
    if (option.tone === "danger-hard") button.classList.add("danger", "hard");

    if (Object.hasOwn(option, "avatar")) {
      const avatar = document.createElement("img");
      if (Object.hasOwn(option, "avatarFallback") && option.avatarFallback && option.avatarFallback !== option.avatar) {
        avatar.addEventListener("error", () => {
          if (avatar.dataset.fallbackApplied) return;
          avatar.dataset.fallbackApplied = "true";
          avatar.src = option.avatarFallback;
        });
      }
      avatar.src = option.avatar;
      avatar.alt = "";
      avatar.loading = "lazy";
      avatar.decoding = "async";
      button.classList.add("persona");
      button.appendChild(avatar);
    }

    const label = document.createElement("span");
    label.className = "ot";
    label.textContent = option.label;
    button.appendChild(label);

    if (Object.hasOwn(option, "value")) {
      const value = document.createElement("span");
      value.className = "ov";
      value.textContent = option.value;
      if (Object.hasOwn(option, "badge")) {
        value.classList.add("badge");
        value.dataset.badge = option.badge;
      }
      button.appendChild(value);
    }

    if (Object.hasOwn(option, "description")) {
      const description = document.createElement("span");
      description.className = "od";
      description.textContent = option.description;
      button.appendChild(description);
    }

    if (radioOptions) {
      button.setAttribute("role", "radio");
      button.setAttribute("aria-checked", String(option.selected === true));
      // One Tab stop for the group, on the chosen answer; the arrows reach the rest.
      button.tabIndex = option.selected === true ? 0 : -1;
    }
    if (option.selected === true) button.appendChild(buildCheck());
    // A switch is thrown where it stands: the sheet stays open and the row shows its new state.
    const switched = Object.hasOwn(option, "toggle");
    if (switched) {
      button.classList.add("switch");
      button.setAttribute("role", "switch");
      button.setAttribute("aria-checked", String(option.on === true));
    }

    button.addEventListener("click", async () => {
      if (option.disabled === true || button.getAttribute("aria-disabled") === "true") return;
      if (!switched) return settle(option.id);
      button.setAttribute("aria-checked", String((await option.toggle()) === true));
    });
    return button;
  }

  function buildCheck() {
    const check = document.createElement("span");
    check.className = "check";

    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
    use.setAttribute("href", "#i-check");
    svg.appendChild(use);
    check.appendChild(svg);
    return check;
  }

  function settle(value) {
    const current = state.current;
    if (!current) return;
    current.resolve(current.readResult(value));
    beginClose(current.focusReturn);
    queueMicrotask(showNext);
  }

  function beginClose(focusReturn) {
    state.current = null;
    elements.scrim.classList.remove("show");
    elements.sheet.classList.remove("show");
    document.documentElement.classList.remove("sheet-open");
    document.removeEventListener("keydown", handleKeydown);
    resetDrag();
    const layered = elements.layer?.open;
    if (layered) {
      elements.layer.close();
      hideElements();
      elements.sheet.setAttribute("role", "dialog");
      elements.sheet.setAttribute("aria-modal", "true");
      document.body.append(elements.scrim, elements.sheet);
    }
    restoreFocus(focusReturn);
    if (!layered) waitUntilHidden();
  }

  function handleKeydown(event) {
    const active = document.activeElement;
    if (document.querySelector("dialog:modal") &&
        (!elements.layer?.open || active?.closest("dialog:modal") !== elements.layer)) return;
    if (event.key === "Escape") {
      if (!elements.sheet.contains(event.target)) return;
      event.preventDefault();
      close();
      return;
    }
    const steps = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1, Home: 0, End: 0 };
    if (Object.hasOwn(steps, event.key) && active?.getAttribute("role") === "radio") {
      // The arrows walk the answers; only Enter, Space or a tap chooses one.
      const radios = [...elements.sheet.querySelectorAll('[role="radio"]:not([aria-disabled="true"])')];
      const at = event.key === "Home" ? 0 : event.key === "End" ? radios.length - 1
        : (radios.indexOf(active) + steps[event.key] + radios.length) % radios.length;
      event.preventDefault();
      // The group's one Tab stop goes with the arrows, so Tab leaves from here and comes back here.
      for (const radio of radios) radio.tabIndex = radio === radios[at] ? 0 : -1;
      radios[at]?.focus();
      return;
    }
    if (event.key !== "Tab") return;

    event.preventDefault();
    nextControl(focusableElements(), active, event.shiftKey)?.focus();
  }

  function focusableElements(container = elements.sheet) {
    return [...container.querySelectorAll(FOCUSABLE_SELECTOR)].filter((element) => (
      element instanceof HTMLElement
      && element.tabIndex >= 0
      && !element.matches(":disabled")
      && !element.closest("[hidden], [inert]")
      && getComputedStyle(element).visibility === "visible"
      && Array.from(element.getClientRects()).some(rect => rect.width > 0 && rect.height > 0)
    ));
  }

  function nextControl(controls, active, reverse) {
    const index = controls.indexOf(active);
    if (index < 0) return reverse ? controls.at(-1) : controls[0];
    return controls[(index + (reverse ? -1 : 1) + controls.length) % controls.length];
  }

  function keepDialogFocus(dialog) {
    if (!dialog) return;
    const focusDialog = () => {
      if (dialog.getAttribute("tabindex") !== "-1") dialog.tabIndex = -1;
      dialog.focus();
    };
    const repairFocus = () => {
      const active = document.activeElement;
      const modal = active?.closest("dialog:modal");
      if (!dialog.matches(":modal") || (modal && modal !== dialog)) return;
      if (active !== dialog && !focusableElements(dialog).includes(active)) focusDialog();
    };
    new MutationObserver(repairFocus).observe(dialog, {
      attributes: true, childList: true, characterData: true, subtree: true,
    });

    document.addEventListener("keydown", (event) => {
      if (event.key !== "Tab" || !dialog.matches(":modal")) return;
      const active = document.activeElement;
      const ownsFocus = active?.closest("dialog:modal") === dialog;
      const lostFocus = active === document.body && document.querySelectorAll("dialog:modal").length === 1;
      if (!ownsFocus && !lostFocus) return;
      event.preventDefault();
      const target = nextControl(focusableElements(dialog), active, event.shiftKey);
      if (target) target.focus();
      else focusDialog();
    });
  }

  function optionById(id) {
    for (const button of elements.sheet.querySelectorAll("button.opt:not(.ghost)")) {
      if (button.dataset.id === id && !button.matches(":disabled")) return button;
    }
    return null;
  }

  function firstOption() {
    return elements.sheet.querySelector('button.opt[role="radio"][aria-checked="true"]')
      || elements.sheet.querySelector('button.opt:not(.ghost):not([aria-disabled="true"])');
  }

  function restoreFocus(target) {
    if (
      target instanceof HTMLElement
      && document.contains(target)
      && target.matches(FOCUSABLE_SELECTOR)
      && !target.closest("[hidden], [inert]")
      && target.getClientRects().length > 0
    ) {
      target.focus();
    }
  }

  function waitUntilHidden() {
    if (prefersReducedMotion()) {
      hideElements();
      return;
    }

    let timeoutId = null;
    const cleanup = () => {
      elements.sheet.removeEventListener("transitionend", finish);
      if (timeoutId !== null) window.clearTimeout(timeoutId);
    };
    const cancel = () => {
      cleanup();
      if (state.cancelHide === cancel) state.cancelHide = null;
    };
    const finish = (event) => {
      if (event && event.target !== elements.sheet) return;
      cancel();
      hideElements();
    };

    elements.sheet.addEventListener("transitionend", finish);
    // A fallback for a missed transitionend, after the transition, not before it.
    const slide = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--dur")) * 1000 || 420;
    timeoutId = window.setTimeout(finish, slide + 40);
    state.cancelHide = cancel;
  }

  function cancelPendingHide() {
    state.cancelHide?.();
  }

  function hideElements() {
    elements.scrim.hidden = true;
    elements.sheet.hidden = true;
  }

  function prefersReducedMotion() {
    return Boolean(
      typeof window.matchMedia === "function"
      && window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
  }

  function setupSwipe() {
    elements.sheet.addEventListener("pointerdown", startDrag);
    elements.sheet.addEventListener("pointermove", moveDrag);
    elements.sheet.addEventListener("pointerup", endDrag);
    elements.sheet.addEventListener("pointercancel", resetDrag);
    elements.sheet.addEventListener("lostpointercapture", resetDrag);
  }

  function startDrag(event) {
    if (!state.current || !event.isPrimary || event.button !== 0) return;
    if (event.target instanceof Element && event.target.closest("button")) return;
    // A mouse selects words; it does not swipe.
    if (event.pointerType === "mouse") return;
    // On a scrolled sheet a downward drag on its rows scrolls it back; only the pinned head dismisses.
    if (elements.sheet.scrollTop > 0 && !(event.target instanceof Element && event.target.closest(".sheet-head"))) return;

    state.drag = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
    };
    try {
      elements.sheet.setPointerCapture(event.pointerId);
    } catch {
      resetDrag();
    }
  }

  function moveDrag(event) {
    if (!state.drag || event.pointerId !== state.drag.pointerId) return;
    const deltaX = Math.abs(event.clientX - state.drag.startX);
    const deltaY = event.clientY - state.drag.startY;
    if (deltaY > 0 && deltaY >= deltaX) {
      if (event.cancelable) event.preventDefault();
      elements.sheet.style.transform = `translateY(${deltaY}px)`;
    } else {
      elements.sheet.style.transform = "";
    }
  }

  function endDrag(event) {
    if (!state.drag || event.pointerId !== state.drag.pointerId) return;
    const deltaX = Math.abs(event.clientX - state.drag.startX);
    const deltaY = event.clientY - state.drag.startY;
    const dismiss = deltaY > 72 && deltaY >= deltaX;
    resetDrag();
    if (dismiss) close();
  }

  function resetDrag() {
    if (!elements.sheet) return;
    const pointerId = state.drag?.pointerId;
    state.drag = null;
    elements.sheet.style.transform = "";
    if (pointerId === undefined || !elements.sheet.hasPointerCapture?.(pointerId)) return;
    try {
      elements.sheet.releasePointerCapture(pointerId);
    } catch {
      /* The browser may release capture before dispatching cancellation. */
    }
  }
})();
