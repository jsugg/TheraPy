/* The account gate, loaded only while accounts are on.
 * The app stays covered until the server confirms the sign-in is unlocked:
 * a 401 from /api/auth/me sends the browser to sign in, and offline or a
 * server error keeps the app covered. A sign-in lasts for months, so the app
 * has its own lock (PIN, fingerprint or face): the server decides when it is
 * locked, and this file shows the lock screen over the app, which keeps
 * running beneath it (a call in progress is not cut). Going to the background
 * covers the app until the server confirms it on return; tabs of one sign-in
 * lock together. Downloading, restoring or deleting data asks for an unlock
 * or a sign-in from the last ten minutes first, and any signed-out answer
 * from the API leads back to sign-in. */
(function () {
  "use strict";

  let resolveAccount;
  let storageAccountId;
  const gate = { settled: false, accountId: undefined,
    accountReady: new Promise(resolve => { resolveAccount = resolve; }) };
  window.TherapyAccountGate = gate;

  function setAccount(accountId) {
    if (gate.accountId === accountId) return;
    gate.accountId = accountId;
    if (accountId !== undefined) resolveAccount(accountId);
    document.dispatchEvent(new Event("therapy:account-changed"));
  }

  function confirmAccount(accountId) {
    if (storageAccountId !== undefined && storageAccountId !== accountId) {
      accountTransition = "leaving";
      setAccount(undefined);
      cover();
      location.reload();
      return false;
    }
    storageAccountId = accountId;
    setAccount(accountId);
    return true;
  }

  const COVERED = "therapy-covered";
  const coverStyle = document.createElement("style");
  coverStyle.textContent =
    ":where([data-theme=light]){--ink-000:#edefeb;--ink-100:#ffffff;--ink-300:#d6d9d3;--field-edge:#6b716d;" +
    "--text-hi:#181d1b;--text-mid:#3c4340;--warn:#875800;--accent:#2a6b5f;--accent-ink:#ffffff;--accent-glow:#1d5047}" +
    "html." + COVERED + " body > :not(.launch):not([data-therapy-gate]):not([data-therapy-onboarding]):not(#crisis-resources[open]){visibility:hidden!important}" +
    "[data-therapy-gate]{position:fixed;inset:0;z-index:2147483647;box-sizing:border-box;display:flex;" +
    "flex-direction:column;gap:1rem;width:100%;height:100%;max-width:none;max-height:none;margin:0;border:0;" +
    "padding:calc(1.5rem + env(safe-area-inset-top,0px)) max(1.5rem,env(safe-area-inset-right,0px))" +
    " calc(1.5rem + env(safe-area-inset-bottom,0px)) max(1.5rem,env(safe-area-inset-left,0px));" +
    "overflow:auto;background:var(--ink-000,#0b0f0e);color:var(--text-hi,#e8edeb);" +
    "font:var(--t-body,.9375rem)/1.55 var(--font-body,system-ui,sans-serif);text-align:center}" +
    "[data-therapy-gate]::backdrop{background:transparent}" +
    "[data-therapy-gate]>*{box-sizing:border-box;width:100%;max-width:22rem;margin-inline:auto}" +
    "[data-therapy-gate]>:first-child{margin-top:auto}[data-therapy-gate]>:last-child{margin-bottom:auto}" +
    "[data-therapy-gate] h1{margin-block:0 .25rem;font:400 2rem/1.2 var(--font-display,Georgia,serif);text-wrap:balance}" +
    "[data-therapy-gate] p{margin-block:0;color:var(--text-mid,#a7b4b1);text-wrap:pretty}" +
    "[data-therapy-gate] form{display:grid;gap:.75rem}" +
    "[data-therapy-gate] button+form{margin-top:.25rem;padding-top:1.25rem;border-top:1px solid var(--ink-300,#26312e)}" +
    "[data-therapy-gate] label{display:grid;gap:.35rem;color:var(--text-mid,#a7b4b1);font-size:.95rem;text-align:left}" +
    "[data-therapy-gate] input{box-sizing:border-box;width:100%;min-width:0;min-height:3rem;padding:.75rem .9rem;" +
    "border:1px solid var(--field-edge,#64716e);border-radius:.75rem;background:var(--ink-100,#141b19);" +
    "color:var(--text-hi,#e8edeb);font:inherit;font-size:max(16px,1.125rem);letter-spacing:.3em;text-align:center}" +
    "[data-therapy-gate] input:focus-visible{outline:2px solid var(--accent,#7fb8ae);outline-offset:1px}" +
    "[data-theme=light] [data-therapy-gate] input{border-color:var(--field-edge)}" +
    "[data-therapy-gate] input[aria-invalid=true]{border-color:var(--warn,#d9a441)}" +
    "[data-therapy-gate] input[aria-invalid=true]:focus-visible{outline-color:var(--warn,#d9a441)}" +
    "[data-therapy-gate] button{box-sizing:border-box;width:100%;min-height:3rem;margin:0 auto;padding:.8rem 1rem;" +
    "border:1px solid var(--accent,#7fb8ae);border-radius:999px;background:transparent;color:var(--text-hi,#e8edeb);" +
    "font:inherit;font-weight:600;cursor:pointer;box-shadow:none}" +
    "[data-therapy-gate] button.is-primary{border-color:transparent;background:var(--accent,#7fb8ae);color:var(--accent-ink,#08110f)}" +
    "[data-therapy-gate] button.is-quiet{border-color:transparent;color:var(--text-mid,#a7b4b1)}" +
    "[data-therapy-gate] button:disabled{opacity:.6;cursor:progress}" +
    "[data-therapy-gate] button:hover:not(:disabled){background:var(--ink-100,#141b19)}" +
    "[data-therapy-gate] button.is-primary:hover:not(:disabled){background:var(--accent,#7fb8ae);filter:brightness(1.08)}" +
    "[data-therapy-gate] button.is-quiet:hover:not(:disabled){background:transparent;color:var(--text-hi,#e8edeb)}" +
    "[data-therapy-gate] :is(button,a,[role=button],summary,label,input,select,textarea){-webkit-tap-highlight-color:transparent}" +
    "[data-therapy-gate] :is(button,[role=button]){touch-action:manipulation;user-select:none;-webkit-user-select:none;-webkit-touch-callout:none;transition:transform 90ms ease,filter 90ms ease}" +
    "[data-therapy-gate] button:active:not(:disabled),[data-therapy-gate] button.is-primary:active:not(:disabled){transform:scale(.975);filter:brightness(.93)}" +
    "@media (prefers-reduced-motion:reduce){[data-therapy-gate] button:active:not(:disabled),[data-therapy-gate] button.is-primary:active:not(:disabled){transform:none}}" +
    "[data-therapy-gate] :focus-visible{outline:2px solid var(--accent-glow,#b6e0d8);outline-offset:2px}" +
    "[data-therapy-gate] a{display:block;width:fit-content;min-height:44px;padding:.65rem .5rem;" +
    "color:var(--text-mid,#a7b4b1);text-underline-offset:.2em}" +
    "#therapy-lock-message{min-height:1.4em;color:var(--warn,#d9a441)}" +
    "#therapy-lock-message:empty{display:none}" +
    "[data-therapy-gate]:not(:has(> #therapy-lock-crisis))>:has(+ #therapy-lock-message:empty){margin-bottom:auto}" +
    "[data-therapy-gate] #therapy-lock-crisis{margin-top:auto;margin-bottom:0;width:fit-content;padding-inline:1.25rem}";
  coverStyle.textContent = coverStyle.textContent.replaceAll("[data-therapy-gate]", ":is([data-therapy-gate],[data-gate-leaving])") +
    "[data-gate-leaving]{pointer-events:none}.pin-digits{-webkit-text-security:disc}";
  (document.head || document.documentElement).append(coverStyle);
  // A tap must not leave a ring on a button the sheet focused for itself.
  const focusFirst = (root) => {
    const first = root.querySelector("button, input, a[href]");
    if (first === document.activeElement) first.blur();
    first?.focus({ focusVisible: first instanceof HTMLInputElement });
  };
  const setCovered = (covered) => {
    const classes = document.documentElement.classList;
    if (classes.contains(COVERED) === covered) return;
    classes.toggle(COVERED, covered);
    document.dispatchEvent(new Event(covered ? "therapy:covered" : "therapy:uncovered"));
  };
  const cover = () => setCovered(true);
  // The Care onboarding check can still be running after sign-in succeeds.
  const finishLaunch = () => document.querySelector(".launch[data-launch=pending]")?.setAttribute("data-launch", "ready");
  const uncover = () => {
    finishLaunch();
    setCovered(false);
  };
  cover();

  const TEXT = {
    en: {
      signOutTitle: "Sign out?",
      discardAndSignOut: "Discard recordings and sign out",
      discardRecordings: "Signing out will discard unsent recordings on this device. Sign out anyway?",
      locked: "TheraPy is locked",
      passkey: "Unlock with fingerprint or face",
      pin: "PIN",
      unlock: "Unlock",
      wrong_pin: "Wrong PIN.",
      wait: "Too many wrong PINs. Try again in {minutes} minutes.",
      failed: "That did not work. Try again.",
      sign_in_again: "Sign in again",
      offer_title: "Lock TheraPy on this device?",
      offer_body:
        "You stay signed in for months. A lock asks for your fingerprint, face or a PIN when you open the app or come back to it after a few minutes.",
      offer_body_pin:
        "You stay signed in for months. A lock asks for a PIN when you open the app or come back to it after a few minutes.",
      offer_passkey: "Use fingerprint or face",
      new_pin: "New PIN (4 to 12 digits)",
      again: "The same PIN again",
      set_pin: "Set PIN",
      not_same: "The two PINs are not the same.",
      later: "Not now",
      confirm_title: "Confirm it is you",
      confirm_body: "Your data leaves or changes for good. Unlock or sign in again first.",
      cancel: "Cancel",
      lock_now: "Lock",
      unreachable: "TheraPy cannot check the lock right now",
      unreachable_body: "The connection or the server may be down. Try again in a moment.",
      enter_pin: "Enter your PIN.",
      retry: "Try again",
    },
    es: {
      signOutTitle: "¿Cerrar sesión?",
      discardAndSignOut: "Borrar grabaciones y cerrar sesión",
      discardRecordings: "Si cierras sesión, se borrarán las grabaciones sin enviar de este dispositivo. ¿Cerrar sesión de todos modos?",
      locked: "TheraPy está bloqueada",
      passkey: "Desbloquear con huella o cara",
      pin: "PIN",
      unlock: "Desbloquear",
      wrong_pin: "PIN incorrecto.",
      wait: "Demasiados PIN incorrectos. Inténtalo dentro de {minutes} minutos.",
      failed: "No ha funcionado. Inténtalo de nuevo.",
      sign_in_again: "Volver a iniciar sesión",
      offer_title: "¿Bloquear TheraPy en este dispositivo?",
      offer_body:
        "Tu sesión dura meses. El bloqueo pide tu huella, tu cara o un PIN al abrir la app o al volver a ella tras unos minutos.",
      offer_body_pin:
        "Tu sesión dura meses. El bloqueo pide un PIN al abrir la app o al volver a ella tras unos minutos.",
      offer_passkey: "Usar huella o cara",
      new_pin: "PIN nuevo (de 4 a 12 cifras)",
      again: "El mismo PIN otra vez",
      set_pin: "Guardar PIN",
      not_same: "Los dos PIN no coinciden.",
      later: "Ahora no",
      confirm_title: "Confirma que eres tú",
      confirm_body: "Tus datos salen o cambian para siempre. Desbloquea o vuelve a iniciar sesión antes.",
      cancel: "Cancelar",
      lock_now: "Bloquear",
      unreachable: "TheraPy no puede comprobar el bloqueo ahora",
      unreachable_body: "Puede que la conexión o el servidor no respondan. Inténtalo de nuevo en un momento.",
      enter_pin: "Escribe tu PIN.",
      retry: "Reintentar",
    },
    pt: {
      signOutTitle: "Sair?",
      discardAndSignOut: "Apagar gravações e sair",
      discardRecordings: "Ao sair, as gravações não enviadas neste dispositivo serão apagadas. Sair mesmo assim?",
      locked: "O TheraPy está bloqueado",
      passkey: "Desbloquear com digital ou rosto",
      pin: "PIN",
      unlock: "Desbloquear",
      wrong_pin: "PIN incorreto.",
      wait: "Muitos PINs incorretos. Tente de novo em {minutes} minutos.",
      failed: "Não funcionou. Tente de novo.",
      sign_in_again: "Entrar de novo",
      offer_title: "Bloquear o TheraPy neste dispositivo?",
      offer_body:
        "Você continua conectado por meses. O bloqueio pede sua digital, seu rosto ou um PIN ao abrir o app ou ao voltar a ele depois de alguns minutos.",
      offer_body_pin:
        "Você continua conectado por meses. O bloqueio pede um PIN ao abrir o app ou ao voltar a ele depois de alguns minutos.",
      offer_passkey: "Usar digital ou rosto",
      new_pin: "Novo PIN (de 4 a 12 dígitos)",
      again: "O mesmo PIN de novo",
      set_pin: "Salvar PIN",
      not_same: "Os dois PINs não são iguais.",
      later: "Agora não",
      confirm_title: "Confirme que é você",
      confirm_body: "Seus dados saem ou mudam para sempre. Desbloqueie ou entre de novo antes.",
      cancel: "Cancelar",
      lock_now: "Bloquear",
      unreachable: "O TheraPy não consegue verificar o bloqueio agora",
      unreachable_body: "A conexão ou o servidor pode estar fora do ar. Tente de novo em instantes.",
      enter_pin: "Digite seu PIN.",
      retry: "Tentar de novo",
    },
  };
  // The App language chosen in More wins over the browser's, as in the app itself.
  let chosenLang = "";
  try { chosenLang = window.localStorage.getItem("uiLanguage") || ""; } catch (_) { /* no storage */ }
  const browserLang = (chosenLang || navigator.language || "en").toLowerCase().slice(0, 2);
  const lang = browserLang in TEXT ? browserLang : "en";
  const t = (key) => TEXT[lang][key] || TEXT.en[key];

  const OFFER_LATER_KEY = "therapy.lock.offer.later";
  const OFFER_LATER_MS = 30 * 24 * 3600 * 1000;
  const HEARTBEAT_MS = 60 * 1000;
  const USE_REPORT_MS = 30 * 1000;
  const MY_DATA = ["data-export", "data-restore", "data-delete", "account-delete"];
  const TAB = Array.from(crypto.getRandomValues(new Uint8Array(12)), (b) => b.toString(16).padStart(2, "0")).join("");
  const tabs = "BroadcastChannel" in window ? new BroadcastChannel("therapy-lock") : null;

  let state = null;
  let sheet = null;
  let focusReturn = null;
  let madeInert = [];
  let heartbeat = null;
  let afterUnlock = null;
  let usedSince = false;
  let lastUseReport = 0;
  let lockEpoch = 0;
  let lockedElsewhere = false;
  let accountTransition = null;
  const onboardingSteps = new Set();
  const beforeSignOut = new Set();
  let onboardingActive;
  let onboardingDone = false;
  gate.registerOnboardingStep = (step) => {
    onboardingSteps.add(step);
    onboardingDone = false;
    return () => onboardingSteps.delete(step);
  };
  gate.registerBeforeSignOut = (fn) => {
    beforeSignOut.add(fn);
    return () => beforeSignOut.delete(fn);
  };

  function cancelOnboarding() {
    onboardingActive?.controller.abort();
    onboardingActive = undefined;
    for (const dialog of document.querySelectorAll("dialog[data-therapy-onboarding][open]")) dialog.close();
  }

  function waitForDialog(dialog, signal) {
    return new Promise((resolve) => {
      const done = () => {
        dialog.removeEventListener("close", done);
        signal.removeEventListener("abort", done);
        resolve();
      };
      if (signal.aborted || !dialog.open) return done();
      dialog.addEventListener("close", done, { once: true });
      signal.addEventListener("abort", done, { once: true });
    });
  }

  async function runOnboarding() {
    if (onboardingDone || onboardingSteps.size === 0) return true;
    if (onboardingActive) return onboardingActive.promise;
    cover();
    closeSheet();
    const controller = new AbortController();
    const { signal } = controller;
    const epoch = lockEpoch;
    const valid = () => !signal.aborted && lockEpoch === epoch && state && !state.locked;
    const operation = { controller, promise: null };
    onboardingActive = operation;
    operation.promise = (async () => {
      const crisis = document.querySelector("#crisis-resources:modal");
      if (crisis) await waitForDialog(crisis, signal);
      for (const step of onboardingSteps) {
        if (!valid()) return false;
        await step({ state, signal });
      }
      while (valid()) {
        const modal = document.querySelector("dialog[data-therapy-onboarding]:modal");
        if (!modal) return onboardingDone = true;
        await waitForDialog(modal, signal);
      }
      return false;
    })().finally(() => {
      if (onboardingActive === operation) onboardingActive = undefined;
    });
    return operation.promise;
  }


  function signInUrl() {
    const back = location.pathname + location.search + location.hash;
    return "/signin.html?return_to=" + encodeURIComponent(back);
  }

  function signIn() {
    if (!gate.accountId) void window.TranscriptCache?.purge();
    resolveStartup?.(false);
    accountTransition = "leaving";
    lockEpoch += 1;
    setAccount(undefined);
    cover();
    cancelOnboarding();
    location.replace(signInUrl());
  }

  function api(method, path, body, extra) {
    return fetch(path, Object.assign({
      method,
      credentials: "same-origin",
      cache: "no-store",
      headers: body === undefined ? {} : { "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    }, extra || {}));
  }

  const hasLock = (account = state) => Boolean(account && (account.pin_set || account.passkeys > 0));
  const installedLaunch = location.search === "?launch=installed" || navigator.standalone ||
    matchMedia("(display-mode: standalone), (display-mode: minimal-ui), (display-mode: fullscreen)").matches;
  // Once unlocked, an installed app stays in the chat. An update waits for Refresh or the next opening.
  gate.holdsUpdate = () => installedLaunch && hasLock();
  // The app's own reload is not a new window, so there the server's grace period decides. Its mark
  // is spent on arrival and lives in this window's history, which a new window does not have.
  const { ownReload, ...historyEntry } = history.state ?? {};
  if (ownReload) history.replaceState(Object.keys(historyEntry).length ? historyEntry : null, "");
  const sameWindow = ownReload && performance.getEntriesByType("navigation")[0]?.type === "reload";
  gate.reload = () => {
    history.replaceState({ ...history.state, ownReload: true }, "");
    location.reload();
  };

  let resolveStartup;
  let startup = installedLaunch && new Promise(resolve => { resolveStartup = resolve; });

  function allowPrivateRequests() {
    resolveStartup?.(true);
    startup = null;
  }

  function waitForStartup(signal) {
    if (!signal) return startup;
    signal.throwIfAborted();
    return new Promise((resolve, reject) => {
      const abort = () => reject(signal.reason);
      signal.addEventListener("abort", abort, { once: true });
      startup.then(allowed => {
        signal.removeEventListener("abort", abort);
        resolve(allowed);
      });
    });
  }

  function encode(buffer) {
    let text = "";
    for (const byte of new Uint8Array(buffer)) text += String.fromCharCode(byte);
    return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  }

  function decode(text) {
    const padded = text.replace(/-/g, "+").replace(/_/g, "/") + "===".slice((text.length + 3) % 4);
    return Uint8Array.from(atob(padded), (c) => c.charCodeAt(0));
  }

  function element(tag, attributes, children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attributes || {})) {
      if (key === "text") node.textContent = value;
      else node.setAttribute(key, value);
    }
    for (const child of children || []) node.append(child);
    return node;
  }

  function say(text) {
    const message = document.getElementById("therapy-lock-message");
    if (message) message.textContent = text;
  }

  let pendingDiscard = null;

  function askToDiscard() {
    return new Promise(resolve => {
      openSheet("therapy-signout", t("signOutTitle"), [
        element("p", {text: t("discardRecordings")}),
        button("therapy-signout-cancel", t("cancel"), closeSheet, "is-primary"),
        button("therapy-signout-discard", t("discardAndSignOut"), () => {
          resolve(true);
          closeSheet();
        }, "is-quiet"),
      ]);
      pendingDiscard = resolve;
    });
  }

  function closeSheet() {
    pendingDiscard?.(false);
    pendingDiscard = null;
    const back = focusReturn;
    focusReturn = null;
    sheet?.close?.();
    if (sheet) sheet.remove();
    sheet = null;
    for (const node of madeInert) node.inert = false;
    madeInert = [];
    // Focus goes back where it was, not to the page body.
    if (back instanceof HTMLElement && back.isConnected) back.focus();
  }

  function openSheet(id, title, children, required = false) {
    if (required) finishLaunch();
    const crisis = document.getElementById("crisis-resources");
    const keepCrisis = required && crisis?.matches(":modal");
    const crisisButton = children.find((node) => node?.id === "therapy-lock-crisis");
    const main = crisisButton ? children.filter((node) => node !== crisisButton) : children;
    const content = [
      element("h1", { id: id + "-title", text: title }),
      ...main,
      element("p", { id: "therapy-lock-message", role: "alert" }),
      ...(crisisButton ? [crisisButton] : []),
    ];
    if (required && sheet?.matches(":modal")) {
      sheet.id = id;
      sheet.setAttribute("aria-labelledby", id + "-title");
      sheet.replaceChildren(...content);
      if (!keepCrisis) focusFirst(sheet);
      return sheet;
    }
    closeSheet();
    focusReturn = document.activeElement;
    if (keepCrisis) crisis.close();
    for (const node of document.body.children) {
      if (node !== crisis && !node.inert && node.matches(":not(script):not([data-therapy-onboarding])")) {
        node.inert = true;
        madeInert.push(node);
      }
    }
    sheet = element(required ? "dialog" : "div", {
      id, role: "dialog", "aria-modal": "true", "aria-labelledby": id + "-title",
      "data-therapy-gate": "",
    }, content);
    document.body.append(sheet);
    if (required) {
      sheet.addEventListener("cancel", (event) => event.preventDefault());
      sheet.showModal();
      if (keepCrisis) {
        // showModal() remembers this as the focus target when Crisis closes.
        crisisButton?.focus();
        openLockedCrisis(crisis);
      } else focusFirst(sheet);
    } else {
      // Everything behind is inert, so focus has to come in here, and Escape
      // closes it like any other dismissible dialog.
      focusFirst(sheet);
      sheet.addEventListener("keydown", (event) => {
        if (event.key !== "Escape") return;
        event.preventDefault();
        afterUnlock = null;
        closeSheet();
      });
    }
    return sheet;
  }

  function wrapEarlyCrisisFocus(event) {
    if (event.defaultPrevented || event.key !== "Tab") return;
    const active = document.activeElement;
    const crisis = active?.closest("#crisis-resources:modal");
    if (!crisis || crisis.querySelector("#crisis-country-settings:not([hidden])")) return;
    const close = crisis.querySelector(".dialog-close");
    const directory = crisis.querySelector("#crisis-fallback a");
    if (active !== (event.shiftKey ? close : directory)) return;
    event.preventDefault();
    (event.shiftKey ? directory : close)?.focus();
  }

  function openLockedCrisis(crisis) {
    if (window.CrisisResources?.open) window.CrisisResources.open({ inline: true });
    else if (typeof window.openCrisisResources === "function") window.openCrisisResources({ inline: true });
    else {
      window.addEventListener("keydown", wrapEarlyCrisisFocus);
      crisis.showModal();
    }
  }

  function withCrisisButton(children) {
    const crisis = document.getElementById("crisis-resources");
    if (!crisis) return children;
    const previousOpener = sheet?.querySelector("#therapy-lock-crisis");
    if (previousOpener) {
      previousOpener.className = "is-quiet";
      return [...children, previousOpener];
    }
    const title = crisis.querySelector("#crisis-heading").textContent.trim();
    const opener = button("therapy-lock-crisis", title, () => openLockedCrisis(crisis), "is-quiet");
    opener.dataset.i18n = "crisisResources";
    return [...children, opener];
  }

  gate.crisisButton = () => withCrisisButton([])[0];

  function afterCrisis(show) {
    const epoch = lockEpoch;
    const attempt = () => {
      if (epoch !== lockEpoch || document.documentElement.classList.contains(COVERED)) return;
      const crisis = document.querySelector("#crisis-resources:modal");
      if (crisis) crisis.addEventListener("close", attempt, { once: true });
      else show();
    };
    attempt();
  }

  function button(id, text, onClick, kind) {
    const node = element("button", { id, type: "button", text });
    if (kind) node.className = kind;
    node.addEventListener("click", onClick);
    return node;
  }

  function pinInput(name, label) {
    return element("label", {}, [
      label,
      element("input", {
        // A password field makes Chrome offer saved passwords and ask to save the PIN, whatever
        // autocomplete says, so there the digits are hidden by text-security instead. An iPhone
        // keeps it: that is how Face ID fills in a saved PIN.
        name, type: "standalone" in navigator ? "password" : "text", class: "pin-digits",
        inputmode: "numeric", autocomplete: "off", spellcheck: "false",
        pattern: "[0-9]*", maxlength: "12",
      }),
    ]);
  }

  function reveal() {
    if (onboardingActive || document.querySelector("dialog[data-therapy-onboarding]:modal")) return;
    if (sheet?.matches(":modal")) closeSheet();
    uncover();
  }

  function showChecking() {
    cover();
  }

  function showUnreachable() {
    resolveStartup?.(false);
    stopHeartbeat();
    cover();
    if (document.getElementById("therapy-unreachable")) return;
    cancelOnboarding();
    openSheet("therapy-unreachable", t("unreachable"), withCrisisButton([
      element("p", { text: t("unreachable_body") }),
      button("therapy-retry", t("retry"), () => { closeSheet(); check(); }, "is-primary"),
    ]), true);
  }

  async function lockNow() {
    lockEpoch += 1;
    state = Object.assign({}, state, { locked: true });
    showLock();
    if (tabs) tabs.postMessage("locked");
    try {
      const response = await api("POST", "/api/auth/lock");
      if (response.status === 401) signIn();
    } catch (_) {
      /* offline: this tab is locked; the server locks on its own clock */
    }
  }

  // The PIN can be typed from the start. The fade counts drawn frames, at most 60 ms each: on a busy
  // phone a timed one was over before its first frame, and the PIN cut in.
  function riseFromGlow(lock) {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const fade = lock.animate({ opacity: [0, 1] }, { duration: 400, easing: "ease-in-out" });
    fade.pause();
    let last;
    requestAnimationFrame(function step(now) {
      if (last !== undefined) fade.currentTime += Math.min(now - last, 60);
      last = now;
      if (fade.currentTime < 400) requestAnimationFrame(step);
      else fade.finish();
    });
  }

  // The PIN screen stays as a picture until the chat is behind it, then dissolves into it.
  function leavingPicture() {
    if (sheet?.id !== "therapy-lock") return null;
    const picture = element("div", { "data-gate-leaving": "", "aria-hidden": "true" }, [...sheet.cloneNode(true).childNodes]);
    picture.inert = true;
    document.body.append(picture);
    return picture;
  }

  function dissolve(picture) {
    const duration = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 400;
    const remove = () => picture.remove();
    picture.animate({ opacity: [1, 0] }, { duration, easing: "ease-in-out", fill: "forwards" }).finished.then(remove, remove);
  }

  async function unlocked() {
    state = Object.assign({}, state, { locked: false });
    usedSince = false;
    lastUseReport = Date.now();
    const next = afterUnlock;
    afterUnlock = null;
    const picture = leavingPicture();
    closeSheet();
    const epoch = lockEpoch;
    const leave = () => dissolve(picture);
    if (picture) document.addEventListener("therapy:uncovered", leave, { once: true });
    try {
      await apply(state);
    } finally {
      if (document.documentElement.classList.contains(COVERED)) {
        document.removeEventListener("therapy:uncovered", leave);
        picture?.remove();
      }
    }
    if (epoch === lockEpoch && state && !state.locked && !onboardingActive) next?.();
  }

  // The field a lock message is about is marked, described by it and focused.
  function markField(input, invalid) {
    if (!invalid) {
      input.removeAttribute("aria-invalid");
      input.removeAttribute("aria-describedby");
      return;
    }
    input.setAttribute("aria-invalid", "true");
    input.setAttribute("aria-describedby", "therapy-lock-message");
    input.focus();
  }

  async function unlockWithPin(event) {
    event.preventDefault();
    const input = event.target.querySelector("input");
    if (!input.value) {
      markField(input, true);
      return say(t("enter_pin"));
    }
    // One PIN in flight at a time: a second tap would count as a second try.
    const submit = event.target.querySelector('button[type="submit"]');
    if (submit?.disabled) return;
    markField(input, false);
    if (submit) submit.disabled = true;
    try {
      const response = await api("POST", "/api/auth/unlock/pin", { pin: input.value });
      input.value = "";
      if (response.ok) return unlocked();
      if (response.status === 401) return signIn();
      markField(input, true);
      if (response.status === 429) {
        const body = await response.json().catch(() => ({}));
        const minutes = Math.max(1, Math.ceil((body.retry_after || 60) / 60));
        return say(t("wait").replace("{minutes}", String(minutes)));
      }
      say(response.status === 403 ? t("wrong_pin") : t("failed"));
    } finally {
      if (submit?.isConnected) submit.disabled = false;
    }
  }

  async function unlockWithPasskey() {
    try {
      const options = await (await api("POST", "/api/auth/unlock/passkey/options")).json();
      const assertion = await navigator.credentials.get({
        publicKey: {
          challenge: decode(options.challenge),
          rpId: options.rp_id,
          allowCredentials: options.allow.map((id) => ({ type: "public-key", id: decode(id) })),
          userVerification: "required",
          timeout: 60000,
        },
      });
      const response = await api("POST", "/api/auth/unlock/passkey", {
        credential_id: encode(assertion.rawId),
        client_data_json: encode(assertion.response.clientDataJSON),
        authenticator_data: encode(assertion.response.authenticatorData),
        signature: encode(assertion.response.signature),
      });
      if (response.ok) return unlocked();
      if (response.status === 401) return signIn();
    } catch (_) {
      /* cancelled or unavailable: the PIN and a fresh sign-in remain */
    }
    say(t("failed"));
  }

  function unlockChoices() {
    const children = [];
    if (state.passkeys > 0 && window.PublicKeyCredential) {
      children.push(button("therapy-lock-passkey", t("passkey"), unlockWithPasskey, "is-primary"));
    }
    if (state.pin_set) {
      const form = element("form", { id: "therapy-lock-pin" }, [
        pinInput("pin", t("pin")),
        element("button", { type: "submit", text: t("unlock"), class: children.length ? "" : "is-primary" }),
      ]);
      form.addEventListener("submit", unlockWithPin);
      children.push(form);
    }
    children.push(element("a", { href: signInUrl(), text: t("sign_in_again") }));
    return children;
  }

  function showLock() {
    stopHeartbeat();
    cover();
    document.querySelector("[data-gate-leaving]")?.remove();
    cancelOnboarding();
    if (document.getElementById("therapy-lock")) return;
    afterUnlock = null;
    const glow = document.querySelector(".launch[data-launch=pending]")?.getClientRects().length;
    const lock = openSheet("therapy-lock", t("locked"), withCrisisButton(unlockChoices()), true);
    if (glow) riseFromGlow(lock);
  }

  function confirmItIsYou(proceed) {
    afterCrisis(() => {
      afterUnlock = proceed;
      openSheet("therapy-confirm", t("confirm_title"), [
        element("p", { text: t("confirm_body") }),
        ...unlockChoices(),
        button("therapy-confirm-cancel", t("cancel"), () => {
          afterUnlock = null;
          closeSheet();
        }, "is-quiet"),
      ]);
    });
  }

  gate.confirmRecentUnlock = async (proceed) => {
    const epoch = lockEpoch;
    try {
      const response = await api("GET", "/api/auth/me");
      if (response.status === 401) return signIn();
      if (!response.ok) return;
      const verified = await response.json();
      if (epoch !== lockEpoch) return;
      state = verified;
    } catch {
      return;
    }
    if (state.locked) return showLock();
    if (state.recently_unlocked) return proceed();
    confirmItIsYou(proceed);
  };

  let passing = false;
  document.addEventListener("click", (event) => {
    const target = event.target.closest && event.target.closest("button");
    if (passing || !target || !MY_DATA.includes(target.id)) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    void gate.confirmRecentUnlock(() => {
      passing = true;
      try { target.click(); } finally { passing = false; }
    });
  }, true);

  const pageFetch = window.fetch.bind(window);
  const publicStartup = new Set(["/api/version", "/api/crisis-resources", "/api/push/public-key", "/api/telemetry/client"]);
  window.fetch = async function (input, init) {
    const url = new URL(input instanceof Request ? input.url : String(input), location.href);
    const app = url.origin === location.origin && url.pathname.startsWith("/api/") && !url.pathname.startsWith("/api/auth/");
    // Startup reads can race the lock POST while the last window's grace period is still valid.
    if (startup && app && !publicStartup.has(url.pathname)) {
      const signal = init?.signal ?? (input instanceof Request ? input.signal : null);
      if (!await waitForStartup(signal)) return new Response(null, { status: 503 });
    }
    const response = await pageFetch(input, init);
    if (response.status === 401 || response.status === 423) {
      // The gate's own /api/auth calls handle their 401 and 423 themselves.
      if (app) {
        if (response.status === 401) signIn();
        // The server locked on its own clock before a heartbeat told this tab.
        else if (state && !state.locked) {
          lockEpoch += 1;
          state = Object.assign({}, state, { locked: true });
          showLock();
        }
      }
    }
    return response;
  };

  async function registerPasskey() {
    try {
      const offered = await api("POST", "/api/auth/passkeys/options");
      if (offered.status === 403) return confirmItIsYou(registerPasskey);
      const options = await offered.json();
      const credential = await navigator.credentials.create({
        publicKey: {
          challenge: decode(options.challenge),
          rp: { id: options.rp_id, name: "TheraPy" },
          user: { id: decode(options.user_id), name: "TheraPy", displayName: "TheraPy" },
          pubKeyCredParams: options.algorithms.map((alg) => ({ type: "public-key", alg })),
          excludeCredentials: options.exclude.map((id) => ({ type: "public-key", id: decode(id) })),
          authenticatorSelection: {
            authenticatorAttachment: "platform",
            userVerification: "required",
            residentKey: "discouraged",
          },
          attestation: "none",
          timeout: 60000,
        },
      });
      const reply = credential.response;
      const response = await api("POST", "/api/auth/passkeys", {
        credential_id: encode(credential.rawId),
        client_data_json: encode(reply.clientDataJSON),
        authenticator_data: encode(reply.getAuthenticatorData()),
        public_key: encode(reply.getPublicKey()),
        algorithm: reply.getPublicKeyAlgorithm(),
      });
      if (response.status === 403) return confirmItIsYou(registerPasskey);
      if (response.ok) {
        state = Object.assign({}, state, { passkeys: (await response.json()).passkeys });
        closeSheet();
        startHeartbeat();
        return;
      }
    } catch (_) {
      /* cancelled or unavailable: a PIN can still be set */
    }
    say(t("failed"));
  }

  async function setPin(event) {
    event.preventDefault();
    const form = event.target.closest("form");
    const pin = form.elements.pin.value;
    const again = form.elements.again;
    markField(form.elements.pin, false);
    markField(again, pin !== again.value);
    if (pin !== again.value) return say(t("not_same"));
    const submit = form.querySelector('button[type="submit"]');
    if (submit?.disabled) return;
    if (submit) submit.disabled = true;
    try {
      await savePin(pin, form.elements.pin);
    } finally {
      if (submit?.isConnected) submit.disabled = false;
    }
  }

  async function savePin(pin, field) {
    const response = await api("PUT", "/api/auth/pin", { pin });
    if (response.status === 403) return confirmItIsYou(() => savePin(pin, field));
    if (response.status === 422 && field?.isConnected) markField(field, true);
    if (!response.ok) return say(t(response.status === 422 ? "new_pin" : "failed"));
    state = Object.assign({}, state, { pin_set: true });
    closeSheet();
    startHeartbeat();
  }

  async function showOffer() {
    const later = Number(localStorage.getItem(OFFER_LATER_KEY) || 0);
    if (Date.now() - later < OFFER_LATER_MS) return;
    const platform = window.PublicKeyCredential &&
      PublicKeyCredential.isUserVerifyingPlatformAuthenticatorAvailable &&
      await PublicKeyCredential.isUserVerifyingPlatformAuthenticatorAvailable().catch(() => false);
    const children = [element("p", { text: t(platform ? "offer_body" : "offer_body_pin") })];
    if (platform) children.push(button("therapy-lock-offer-passkey", t("offer_passkey"), registerPasskey, "is-primary"));
    const form = element("form", { id: "therapy-lock-offer-pin" }, [
      pinInput("pin", t("new_pin")),
      pinInput("again", t("again")),
      element("button", { type: "submit", text: t("set_pin"), class: platform ? "" : "is-primary" }),
    ]);
    form.addEventListener("submit", setPin);
    children.push(form);
    children.push(button("therapy-lock-offer-later", t("later"), () => {
      localStorage.setItem(OFFER_LATER_KEY, String(Date.now()));
      closeSheet();
    }, "is-quiet"));
    afterCrisis(() => {
      if (!hasLock()) openSheet("therapy-lock-offer", t("offer_title"), children);
    });
  }

  async function apply(body) {
    if (accountTransition) return;
    if (typeof body.owner_generation === "string") gate.ownerGeneration = body.owner_generation;
    if (typeof body.account_id === "string" && body.account_id && !confirmAccount(body.account_id)) return;
    state = body;
    const deleteAccount = document.getElementById("account-delete");
    if (deleteAccount) {
      deleteAccount.hidden = !(state.mode === "required" && state.signed_in && state.owner === false);
    }
    if (state.locked) return showLock();
    const epoch = lockEpoch;
    try {
      // Care onboarding also needs private API access.
      allowPrivateRequests();
      if (!await runOnboarding() || lockEpoch !== epoch || state.locked) return;
      if (document.visibilityState !== "visible") return;
      const wasCovered = document.documentElement.classList.contains(COVERED);
      reveal();
      startHeartbeat();
      if (wasCovered && !hasLock() && !document.documentElement.classList.contains(COVERED)) await showOffer();
    } catch {
      if (lockEpoch === epoch && !state.locked) showUnreachable();
    }
  }

  const domReady = () => document.readyState !== "loading" ? Promise.resolve() :
    new Promise((resolve) => document.addEventListener("DOMContentLoaded", resolve, { once: true }));

  async function report(visible, returning) {
    if (!hasLock()) return;
    if (!visible) {
      stopHeartbeat();
      if (pendingDiscard) closeSheet();
      cover();
      api("POST", "/api/auth/presence", { visible: false, tab: TAB }, { keepalive: true }).catch(() => {});
      return;
    }
    // A resumed app reuses its document, including the finished splash.
    const glow = returning && setTimeout(() => {
      if (document.visibilityState === "visible" && document.documentElement.classList.contains(COVERED)
          && !sheet?.matches(":modal") && !onboardingActive) {
        document.querySelector(".launch[data-launch=ready]")?.setAttribute("data-launch", "pending");
      }
    }, 250);
    const active = usedSince;
    usedSince = false;
    if (active) lastUseReport = Date.now();
    const epoch = lockEpoch;
    try {
      const response = await api("POST", "/api/auth/presence", { visible: true, tab: TAB, active });
      if (response.status === 401) return signIn();
      if (response.ok) {
        const body = await response.json();
        // An answer to a request sent before a Lock press must not reopen the app.
        if (epoch === lockEpoch) await apply(body);
        return;
      }
    } catch (_) {
      /* offline: the server locks on its own clock */
    } finally {
      if (glow) clearTimeout(glow);
    }
    if (returning) showUnreachable();
  }

  function startHeartbeat() {
    if (heartbeat !== null || !hasLock() || document.visibilityState !== "visible") return;
    heartbeat = setInterval(() => report(true), HEARTBEAT_MS);
  }

  function stopHeartbeat() {
    if (heartbeat !== null) clearInterval(heartbeat);
    heartbeat = null;
  }

  function used() {
    if (document.visibilityState !== "visible" || !state || state.locked ||
        document.documentElement.classList.contains(COVERED)) return;
    usedSince = true;
    if (Date.now() - lastUseReport >= USE_REPORT_MS) report(true);
  }

  for (const kind of ["pointerdown", "keydown", "touchstart"]) {
    document.addEventListener(kind, used, { capture: true, passive: true });
  }

  document.addEventListener("visibilitychange", () => {
    const visible = document.visibilityState === "visible";
    if (visible && !hasLock() && state && !state.locked && document.documentElement.classList.contains(COVERED)) {
      void apply(state);
      return;
    }
    void report(visible, visible);
  });

  if (tabs) {
    tabs.addEventListener("message", (event) => {
      if (event.data === "signed-out") return signIn();
      if (event.data !== "locked") return;
      if (!state) {
        lockedElsewhere = true;
        return;
      }
      lockEpoch += 1;
      state = Object.assign({}, state, { locked: true });
      showLock();
    });
  }

  async function check() {
    showChecking();
    const epoch = lockEpoch;
    let response = null;
    let body = null;
    try {
      response = await api("GET", "/api/auth/me");
      if (response.ok) body = await response.json();
    } catch (_) {
      response = null;
    }
    await domReady();
    if (accountTransition || epoch !== lockEpoch) return;
    if (response && response.status === 401) return signIn();
    // A server without the account routes runs with accounts off: today's app.
    if (response && (response.status === 404 || (body && body.mode === "legacy"))) {
      if (!confirmAccount(null)) return;
      allowPrivateRequests();
      closeSheet();
      return uncover();
    }
    if (!body || body.mode !== "required" || !body.signed_in) return showUnreachable();
    // A new installed window must not inherit the previous window's grace period.
    if (installedLaunch && !sameWindow && hasLock(body) && !body.locked) {
      try {
        const locked = await api("POST", "/api/auth/lock");
        if (locked.status === 401) return signIn();
        if (!locked.ok || (await locked.json()).locked !== true) return showUnreachable();
      } catch {
        return showUnreachable();
      }
      if (accountTransition || epoch !== lockEpoch) return;
      body.locked = true;
      tabs?.postMessage("locked");
    }
    if (typeof body.owner_generation === "string") gate.ownerGeneration = body.owner_generation;
    if (typeof body.account_id === "string" && body.account_id && !confirmAccount(body.account_id)) return;
    if (installedLaunch) {
      if (!body.locked) allowPrivateRequests();
      // The PIN shows as soon as it can: the glow never holds it back.
      await domReady();
      if (accountTransition || epoch !== lockEpoch) return;
    }
    if (lockedElsewhere) body.locked = true;
    gate.signedIn = true;
    gate.owner = body.owner === true;
    if (gate.owner) {
      const tools = document.createElement("script");
      const version = document.querySelector('meta[name="therapy-shell-version"]')?.content;
      const digest = /^(?:therapy-shell-)?([a-f0-9]{64})$/.exec(version || "")?.[1];
      tools.src = digest ? `/_shell/${digest}/ui/owner-accounts.js` : "/ui/owner-accounts.js";
      document.head.append(tools);
    }
    await apply(body);
  }

  // Rejects when the server did not sign out, so the caller can say so and the user stays.
  gate.signOut = async () => {
    if (accountTransition) return;
    const accountId = gate.accountId;
    const pending = await window.voiceHasUnsentRecordings?.();
    if (accountTransition || gate.accountId !== accountId || state?.locked || document.hidden) return false;
    if (pending && !await askToDiscard()) return false;
    if (accountTransition || gate.accountId !== accountId || state?.locked) return false;
    lockEpoch += 1;
    accountTransition = "signing-out";
    setAccount(undefined);
    try {
      await Promise.allSettled([...beforeSignOut].map(async (before) => before({ state })));
      const response = await api("POST", "/api/auth/sign-out");
      if (!response.ok) throw new Error(`Sign-out failed (${response.status})`);
    } catch (error) {
      if (accountTransition === "signing-out") {
        accountTransition = null;
        setAccount(accountId);
      }
      throw error;
    }
    accountTransition = "leaving";
    cover();
    cancelOnboarding();
    gate.signedIn = false;
    gate.owner = false;
    stopHeartbeat();
    state = null;
    try { localStorage.removeItem(OFFER_LATER_KEY); } catch (_) { /* no storage */ }
    document.dispatchEvent(new CustomEvent("therapy:signed-out", { detail: { accountId } }));
    tabs?.postMessage("signed-out");
    await Promise.allSettled([
      window.clearSignedOutRecordings?.(accountId),
      window.TranscriptCache?.purge(),
    ]);
    location.replace("/signin.html");
  };

  check().catch(() => showUnreachable()).finally(() => { gate.settled = true; });
})();
