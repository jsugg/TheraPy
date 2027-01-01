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
  const VISUAL_ONLY = "therapy-visual-only";
  const coverStyle = document.createElement("style");
  coverStyle.textContent =
    ":where([data-theme=light]){--ink-000:#efece6;--ink-100:#faf8f5;--ink-300:#d8d4cb;--field-edge:#6b6b65;" +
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
  // A phone's own keyboard sends keys too, but nobody moves through the page with it.
  let byKeyboard = false;
  document.addEventListener("keydown", () => { byKeyboard = matchMedia("(pointer: fine)").matches; }, true);
  document.addEventListener("pointerdown", () => { byKeyboard = false; }, true);
  // A tap must not leave a ring on a button the sheet focused for itself.
  const focusFirst = (root) => {
    const first = root.querySelector("button, input, a[href]");
    if (first === document.activeElement) first.blur();
    first?.focus({ focusVisible: byKeyboard || first instanceof HTMLInputElement });
  };
  const setCovered = (covered, { visualOnly = false } = {}) => {
    const classes = document.documentElement.classList;
    const wasCovered = classes.contains(COVERED);
    const wasVisualOnly = classes.contains(VISUAL_ONLY);
    if (!covered) {
      classes.remove(VISUAL_ONLY);
      if (!wasCovered) return;
      classes.remove(COVERED);
      document.dispatchEvent(new Event("therapy:uncovered"));
      return;
    }
    // Never downgrade an existing hard cover (startup or actual lock) to visual-only.
    const effectiveVisualOnly = visualOnly && (!wasCovered || wasVisualOnly);
    classes.add(COVERED);
    classes.toggle(VISUAL_ONLY, effectiveVisualOnly);
    if (!wasCovered || (wasVisualOnly && !effectiveVisualOnly)) {
      document.dispatchEvent(new CustomEvent("therapy:covered", { detail: { visualOnly: effectiveVisualOnly } }));
    }
  };
  const cover = (options) => setCovered(true, options);
  const obscure = () => setCovered(true, { visualOnly: true });
  gate.isHardLocked = () => {
    const classes = document.documentElement.classList;
    return classes.contains(COVERED) && !classes.contains(VISUAL_ONLY);
  };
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
      device_title: "Use your fingerprint or face on this device?",
      device_body:
        "TheraPy will ask for it when you open the app or come back to it after a few minutes. Your PIN keeps working.",
      here_title: "Choose how to unlock on this device",
      here_body:
        "TheraPy locks when you open it or come back to it after a few minutes. Without a choice here, you sign in again each time.",
      here_title_pin: "Set a PIN to unlock here",
      here_body_pin:
        "TheraPy locks when you open it or come back to it after a few minutes. Without a PIN, you sign in again each time.",
      nothing_here: "Nothing is set up on this device to unlock it. Sign in again to continue.",
      pin_first_title: "Set a PIN first",
      pin_first_body: "Without a fingerprint, a face or a PIN, you would have to sign in again each time TheraPy locks.",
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
      device_title: "¿Usar tu huella o tu cara en este dispositivo?",
      device_body:
        "TheraPy te la pedirá al abrir la app o al volver a ella tras unos minutos. Tu PIN seguirá funcionando.",
      here_title: "Elige cómo desbloquear en este dispositivo",
      here_body:
        "TheraPy se bloquea al abrirla o al volver a ella tras unos minutos. Si no eliges nada aquí, tendrás que iniciar sesión cada vez.",
      here_title_pin: "Crea un PIN para desbloquear aquí",
      here_body_pin:
        "TheraPy se bloquea al abrirla o al volver a ella tras unos minutos. Sin un PIN, tendrás que iniciar sesión cada vez.",
      nothing_here: "En este dispositivo no hay nada configurado para desbloquearla. Vuelve a iniciar sesión para continuar.",
      pin_first_title: "Crea antes un PIN",
      pin_first_body: "Sin huella, cara ni PIN, tendrías que iniciar sesión cada vez que TheraPy se bloquee.",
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
      device_title: "Usar sua digital ou seu rosto neste dispositivo?",
      device_body:
        "O TheraPy vai pedir isso ao abrir o app ou ao voltar a ele depois de alguns minutos. Seu PIN continua funcionando.",
      here_title: "Escolha como desbloquear neste dispositivo",
      here_body:
        "O TheraPy bloqueia ao abrir o app ou ao voltar a ele depois de alguns minutos. Sem uma escolha aqui, você entra de novo a cada vez.",
      here_title_pin: "Crie um PIN para desbloquear aqui",
      here_body_pin:
        "O TheraPy bloqueia ao abrir o app ou ao voltar a ele depois de alguns minutos. Sem um PIN, você entra de novo a cada vez.",
      nothing_here: "Neste dispositivo não há nada configurado para desbloquear. Entre de novo para continuar.",
      pin_first_title: "Crie um PIN antes",
      pin_first_body: "Sem digital, rosto ou PIN, você teria que entrar de novo sempre que o TheraPy bloqueasse.",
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
  const PERSONAL_OFFER_AFTER_TURNS = 2;
  let deferredPersonalOffer = false;
  let baseServerTurns = null;
  let maxServerTurns = 0;
  let completedTurns = 0;
  const HEARTBEAT_MS = 60 * 1000;
  const USE_REPORT_MS = 30 * 1000;
  const RESUME_TIMEOUT_MS = 3500;
  const RESUME_RETRY_TIMEOUT_MS = 4500;
  const RESUME_FAST_RETRY_DELAYS_MS = [300, 700];
  const TRANSIENT_RESUME_STATUSES = new Set([400, 408, 502, 504]);
  const ME_TIMEOUT_MS = 5000;
  const ME_RETRY_TIMEOUT_MS = 4000;
  const LOCK_TIMEOUT_MS = 3500;
  const LOCK_RETRY_TIMEOUT_MS = 3500;
  const HEARTBEAT_TIMEOUT_MS = 8000;
  const ONBOARDING_PRE_DIALOG_TIMEOUT_MS = 8000;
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
  let returningReport = null;
  let backgroundActivityReport = null;
  let lastBackgroundActivityAt = 0;
  let activeCheck = null;
  let presenceSeq = 0;
  let needsPresenceSync = false;

  function cancelBackgroundActivityReport() {
    backgroundActivityReport?.abort();
    backgroundActivityReport = null;
  }

  function cancelReturningReport() {
    cancelBackgroundActivityReport();
    returningReport?.abort();
    returningReport = null;
  }
  // The PIN or a sign-in opened the app just now: the moment to offer this device its own unlock.
  let proved = false;
  try {
    proved = sessionStorage.getItem("therapy.signed.in") === "1";
    sessionStorage.removeItem("therapy.signed.in");
  } catch (_) { /* no storage */ }
  const freshSignIn = proved;
  let asking = null;
  let asked = false;
  let registering = false;
  let reader = false;
  const readerKnown = Promise.resolve(window.PublicKeyCredential?.isUserVerifyingPlatformAuthenticatorAvailable?.())
    .then((available) => { reader = available === true; }, () => {});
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
    const hasInteractiveDialog = () => Boolean(
      document.querySelector("dialog[data-therapy-onboarding][open], #crisis-resources:modal"),
    );
    const operation = { controller, promise: null };
    onboardingActive = operation;
    operation.promise = (async () => {
      const crisis = document.querySelector("#crisis-resources:modal");
      if (crisis) await waitForDialog(crisis, signal);
      let timer = null;
      let observer = null;
      let rejectTimeout = null;
      const clearTimer = () => {
        if (timer !== null) {
          clearTimeout(timer);
          timer = null;
        }
      };
      const syncTimer = () => {
        if (!valid() || hasInteractiveDialog()) {
          clearTimer();
          return;
        }
        if (timer === null && rejectTimeout) {
          timer = setTimeout(() => {
            timer = null;
            if (!valid() || hasInteractiveDialog()) return;
            const error = new DOMException("Onboarding timed out", "TimeoutError");
            rejectTimeout?.(error);
            controller.abort(error);
          }, ONBOARDING_PRE_DIALOG_TIMEOUT_MS);
        }
      };
      const onAbort = () => clearTimer();
      signal.addEventListener("abort", onAbort, { once: true });
      const root = document.body || document.documentElement;
      if (root) {
        observer = new MutationObserver(syncTimer);
        observer.observe(root, {
          childList: true,
          subtree: true,
          attributes: true,
          attributeFilter: ["open"],
        });
      }
      try {
        for (const step of onboardingSteps) {
          if (!valid()) return false;
          let timedOutError = null;
          const stepDone = Promise.resolve().then(() => step({ state, signal }));
          // Keep the abandoned promise from surfacing an unhandled rejection if the timeout wins.
          stepDone.catch(() => {});
          let onCancel = null;
          const race = new Promise((resolve, reject) => {
            rejectTimeout = (error) => {
              timedOutError = error;
              reject(error);
            };
            onCancel = () => {
              if (timedOutError) reject(timedOutError);
              else resolve(undefined);
            };
            signal.addEventListener("abort", onCancel, { once: true });
          });
          syncTimer();
          try {
            await Promise.race([stepDone, race]);
          } finally {
            rejectTimeout = null;
            clearTimer();
            if (onCancel) signal.removeEventListener("abort", onCancel);
          }
          if (timedOutError) throw timedOutError;
          if (!valid()) return false;
        }
      } finally {
        clearTimer();
        observer?.disconnect();
        signal.removeEventListener("abort", onAbort);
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
    needsPresenceSync = false;
    cancelReturningReport();
    activeCheck?.abort();
    setAccount(undefined);
    cover();
    cancelOnboarding();
    location.replace(signInUrl());
  }

  function fetchAttempt(method, path, body, { keepalive, signal, timeoutMs } = {}) {
    if (signal?.aborted) {
      return Promise.reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
    }
    const controller = timeoutMs || signal ? new AbortController() : null;
    let timedOut = false;
    let timer = null;
    const onAbort = controller && signal
      ? () => controller.abort(signal.reason ?? new DOMException("Aborted", "AbortError"))
      : null;
    if (onAbort) signal.addEventListener("abort", onAbort, { once: true });
    if (controller && timeoutMs) {
      timer = setTimeout(() => {
        timedOut = true;
        controller.abort(new DOMException("Request timed out", "TimeoutError"));
      }, timeoutMs);
    }
    const init = {
      method,
      credentials: "same-origin",
      cache: "no-store",
      headers: body === undefined ? {} : { "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    };
    if (keepalive) init.keepalive = true;
    if (controller) init.signal = controller.signal;
    return fetch(path, init).finally(() => {
      if (timer !== null) clearTimeout(timer);
      if (onAbort) signal.removeEventListener("abort", onAbort);
    }).catch((error) => {
      if (timedOut && !signal?.aborted) {
        throw new DOMException("Request timed out", "TimeoutError");
      }
      throw error;
    });
  }

  function sleep(ms, signal) {
    if (!ms || ms <= 0) return Promise.resolve();
    if (signal?.aborted) {
      return Promise.reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
    }
    return new Promise((resolve, reject) => {
      const done = () => {
        signal?.removeEventListener("abort", onAbort);
        resolve();
      };
      const onAbort = () => {
        clearTimeout(timer);
        reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
      };
      const timer = setTimeout(done, ms);
      signal?.addEventListener("abort", onAbort, { once: true });
    });
  }

  async function api(method, path, body, extra) {
    const { timeouts, signal, keepalive, retryStatuses, retryDelays } = extra || {};
    if (!timeouts || timeouts.length === 0) {
      return fetchAttempt(method, path, body, { keepalive, signal });
    }
    let lastError;
    let timeoutAttempts = 0;
    let fastRetries = 0;
    while (true) {
      if (signal?.aborted) {
        throw signal.reason ?? new DOMException("Aborted", "AbortError");
      }
      const timeoutMs = timeouts[Math.min(timeoutAttempts, timeouts.length - 1)];
      try {
        const response = await fetchAttempt(method, path, body, { keepalive, signal, timeoutMs });
        if (retryStatuses?.has(response.status) && retryDelays && fastRetries < retryDelays.length) {
          await sleep(retryDelays[fastRetries], signal);
          fastRetries += 1;
          continue;
        }
        return response;
      } catch (error) {
        lastError = error;
        if (signal?.aborted) throw error;
        if (error?.name === "TimeoutError") {
          timeoutAttempts += 1;
          if (timeoutAttempts >= timeouts.length) throw error;
          continue;
        }
        if (retryDelays && fastRetries < retryDelays.length) {
          await sleep(retryDelays[fastRetries], signal);
          fastRetries += 1;
          continue;
        }
        timeoutAttempts += 1;
        if (timeoutAttempts >= timeouts.length) throw error;
      }
    }
    throw lastError;
  }

  // Each device keeps the id of its own registration, or OFF once its owner said no to one.
  const OFF = "off";
  const deviceKey = () => "therapy.lock.device." + (gate.accountId ?? "");

  function deviceChoice() {
    let kept = null;
    try { kept = localStorage.getItem(deviceKey()); } catch (_) { /* no storage */ }
    return kept === OFF || state?.passkey_ids?.includes(kept) !== false ? kept : null;
  }

  function remember(value) {
    try { localStorage.setItem(deviceKey(), value); } catch (_) { /* no storage */ }
  }

  function ownPasskey() {
    const kept = deviceChoice();
    return window.PublicKeyCredential && kept !== OFF ? kept : null;
  }

  // Nothing here uses the passkey any more, so the device may drop it from its list.
  function discardPasskey(id) {
    window.PublicKeyCredential?.signalUnknownCredential?.({ rpId: location.hostname, credentialId: id }).catch(() => {});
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
  gate.isOwnReload = () => sameWindow;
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

  function sayFailed() {
    if (document.getElementById("therapy-lock-message")) return say(t("failed"));
    window.Toast?.show({ message: t("failed"), duration: 6000, noticeKey: "request-failed" });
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
    asking?.controller.abort();
    sheet?.close?.();
    if (sheet) sheet.remove();
    sheet = null;
    for (const node of madeInert) node.inert = false;
    madeInert = [];
    // Focus goes back where it was, not to the page body.
    if (back instanceof HTMLElement && back.isConnected) back.focus();
  }

  function openSheet(id, title, children, required = false, dismiss = closeSheet) {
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
    // Under the PIN screen's picture, which dissolves into whatever comes next.
    document.body.insertBefore(sheet, document.querySelector("[data-gate-leaving]"));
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
        dismiss();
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
        // A password field makes the browser offer saved passwords and ask to save the PIN,
        // whatever autocomplete says. The digits are hidden by text-security instead.
        name, type: "text", class: "pin-digits", inputmode: "numeric", autocomplete: "off",
        spellcheck: "false",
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
    obscure();
  }

  function showUnreachable() {
    resolveStartup?.(false);
    stopHeartbeat();
    obscure();
    finishLaunch();
    if (document.getElementById("therapy-unreachable")) return;
    cancelOnboarding();
    openSheet("therapy-unreachable", t("unreachable"), withCrisisButton([
      element("p", { text: t("unreachable_body") }),
      button("therapy-retry", t("retry"), () => { closeSheet(); check({ syncPresence: needsPresenceSync }); }, "is-primary"),
    ]), true);
  }

  async function lockNow() {
    lockEpoch += 1;
    state = Object.assign({}, state, { locked: true });
    showLock();
    if (tabs) tabs.postMessage("locked");
    try {
      const response = await api("POST", "/api/auth/lock", undefined, { timeouts: [LOCK_TIMEOUT_MS] });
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
    // An answer to a request sent before the unlock must not lock the app again.
    lockEpoch += 1;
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
      if (response.ok) {
        proved = sheet?.id === "therapy-lock";
        return unlocked();
      }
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

  async function unlockWithPasskey(tapped) {
    // Only one passkey request at a time: tapping while the auto-prompt or a
    // prior tap is already in flight joins it instead of aborting and racing
    // WebAuthn (Android rejects overlapping credentials.get() calls with
    // OperationError and a second /options call overwrites the server's
    // single-use challenge).
    if (asking) {
      if (tapped) {
        say("");
        asking.tapped = true;
      }
      return;
    }
    if (tapped) say("");
    const own = asking = { tapped, open: false, controller: new AbortController() };
    const { signal } = own.controller;
    try {
      const id = ownPasskey();
      const challenged = await api("POST", "/api/auth/unlock/passkey/options", undefined, { signal });
      if (signal.aborted) return;
      if (challenged.status === 401) return signIn();
      const options = await challenged.json();
      if (signal.aborted) return;
      if (!options.allow.includes(id)) throw new Error("not registered");
      own.open = true;
      const assertion = await navigator.credentials.get({
        signal,
        publicKey: {
          challenge: decode(options.challenge),
          rpId: options.rp_id,
          // Only the reader of this device: any other transport brings up the "use another phone" sheet.
          allowCredentials: [{ type: "public-key", id: decode(id), transports: ["internal"] }],
          userVerification: "required",
          timeout: 60000,
        },
      });
      if (signal.aborted) return;
      const response = await api("POST", "/api/auth/unlock/passkey", {
        credential_id: encode(assertion.rawId),
        client_data_json: encode(assertion.response.clientDataJSON),
        authenticator_data: encode(assertion.response.authenticatorData),
        signature: encode(assertion.response.signature),
      }, { signal });
      if (signal.aborted) return;
      if (response.ok) return unlocked();
      if (response.status === 401) return signIn();
    } catch (_) {
      /* cancelled or unavailable: the PIN and a fresh sign-in remain */
    } finally {
      if (asking === own) asking = null;
    }
    if (own.tapped && !signal.aborted) say(t("failed"));
  }

  // The lock asks for the fingerprint or face by itself, once each time it appears. Every browser
  // refuses a page without focus, and with the same error as a cancelled request.
  function askByItself() {
    if (asked || !ownPasskey() || document.visibilityState !== "visible" || !document.getElementById("therapy-lock")) return;
    const crisis = document.querySelector("#crisis-resources:modal");
    if (crisis) return crisis.addEventListener("close", askByItself, { once: true });
    if (!document.hasFocus()) return window.addEventListener("focus", askByItself, { once: true });
    asked = true;
    void unlockWithPasskey(false);
  }

  function unlockChoices() {
    const children = [];
    if (ownPasskey()) {
      children.push(button("therapy-lock-passkey", t("passkey"), () => unlockWithPasskey(true), "is-primary"));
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
    proved = false;
    if (!document.getElementById("therapy-lock")) {
      afterUnlock = null;
      asked = false;
      const glow = document.querySelector(".launch[data-launch=pending]")?.getClientRects().length;
      const lock = openSheet("therapy-lock", t("locked"), withCrisisButton(ownPasskey() || state.pin_set ? unlockChoices() : [
        element("p", { text: t("nothing_here") }),
        button("therapy-lock-signin", t("sign_in_again"), () => location.assign(signInUrl()), "is-primary"),
      ]), true);
      if (glow) riseFromGlow(lock);
    }
    askByItself();
  }

  function lockedByServer() {
    if (!state || state.locked) return;
    lockEpoch += 1;
    state = Object.assign({}, state, { locked: true });
    showLock();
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
      const response = await api("GET", "/api/auth/me", undefined, { timeouts: [ME_TIMEOUT_MS] });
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
        else lockedByServer();
      }
    }
    return response;
  };

  // A signed-out, locked or no longer recent sign-in takes over the screen; `again` follows its unlock.
  function interrupted(response, again) {
    if (response.status === 401) signIn();
    else if (response.status === 423) lockedByServer();
    else if (response.status === 403) confirmItIsYou(again);
    else return false;
    return true;
  }

  // Resolves with whether the person is still where they started, with no other sheet to answer.
  async function registerPasskey() {
    if (registering) return false;
    registering = true;
    try {
      const offered = await api("POST", "/api/auth/passkeys/options");
      if (interrupted(offered, registerPasskey)) return false;
      const options = await offered.json();
      const credential = await navigator.credentials.create({
        publicKey: {
          challenge: decode(options.challenge),
          rp: { id: options.rp_id, name: "TheraPy" },
          user: { id: decode(options.user_id), name: "TheraPy", displayName: "TheraPy" },
          pubKeyCredParams: options.algorithms.map((alg) => ({ type: "public-key", alg })),
          authenticatorSelection: {
            authenticatorAttachment: "platform",
            userVerification: "required",
            residentKey: "discouraged",
          },
          attestation: "none",
          timeout: 60000,
        },
      });
      const id = encode(credential.rawId);
      const reply = credential.response;
      const response = await api("POST", "/api/auth/passkeys", {
        credential_id: id,
        client_data_json: encode(reply.clientDataJSON),
        authenticator_data: encode(reply.getAuthenticatorData()),
        public_key: encode(reply.getPublicKey()),
        algorithm: reply.getPublicKeyAlgorithm(),
      });
      if (response.ok) {
        const { passkeys } = await response.json();
        state = Object.assign({}, state, { passkeys, passkey_ids: [...(state.passkey_ids ?? []), id] });
        remember(id);
        tabs?.postMessage("locks-changed");
        closeSheet();
        startHeartbeat();
        return !state.locked;
      }
      discardPasskey(id);
      if (interrupted(response, registerPasskey)) return false;
    } catch (_) {
      /* cancelled or unavailable: the PIN remains */
    } finally {
      registering = false;
    }
    sayFailed();
    return !state?.locked;
  }

  async function removePasskey() {
    const id = ownPasskey();
    try {
      const response = await api("DELETE", "/api/auth/passkeys/" + id);
      if (interrupted(response, removePasskey)) return false;
      if (response.status === 409) return askForPinFirst(removePasskey);
      if (response.ok || response.status === 404) {
        remember(OFF);
        const passkey_ids = (state.passkey_ids ?? []).filter((kept) => kept !== id);
        state = Object.assign({}, state, { passkeys: passkey_ids.length, passkey_ids });
        discardPasskey(id);
        tabs?.postMessage("locks-changed");
        return !state.locked;
      }
    } catch (_) {
      /* offline: it stays on */
    }
    sayFailed();
    return !state?.locked;
  }

  // Whether this device unlocks with its fingerprint or face, or null where it cannot.
  gate.deviceUnlock = () => gate.signedIn && (reader || ownPasskey()) ? Boolean(ownPasskey()) : null;
  gate.setDeviceUnlock = (on) => on ? registerPasskey() : removePasskey();

  function askForPinFirst(proceed) {
    afterCrisis(() => openSheet("therapy-pin-first", t("pin_first_title"), withCrisisButton([
      element("p", { text: t("pin_first_body") }),
      pinForm("therapy-pin-first-form", true, proceed),
      button("therapy-pin-first-cancel", t("cancel"), closeSheet, "is-quiet"),
    ])));
    return false;
  }

  function pinForm(id, primary, done) {
    const form = element("form", { id }, [
      pinInput("pin", t("new_pin")),
      pinInput("again", t("again")),
      element("button", { type: "submit", text: t("set_pin"), class: primary ? "is-primary" : "" }),
    ]);
    form.addEventListener("submit", (event) => setPin(event, done));
    return form;
  }

  async function setPin(event, done) {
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
      await savePin(pin, form.elements.pin, done);
    } finally {
      if (submit?.isConnected) submit.disabled = false;
    }
  }

  async function savePin(pin, field, done) {
    const response = await api("PUT", "/api/auth/pin", { pin });
    if (response.status === 403) return confirmItIsYou(() => savePin(pin, field, done));
    if (response.status === 422 && field?.isConnected) markField(field, true);
    if (!response.ok) return say(t(response.status === 422 ? "new_pin" : "failed"));
    state = Object.assign({}, state, { pin_set: true });
    tabs?.postMessage("locks-changed");
    closeSheet();
    startHeartbeat();
    done?.();
  }

  // An account without a lock is offered one. On a confirmed personal device with fewer than
  // two completed turns, defer the first lock offer until after Turn 2 (shared devices stay
  // immediate). After a PIN or sign-in, also offer a device-local unlock if none exists here.
  function afterModals(show, onAbort) {
    const epoch = lockEpoch;
    const attempt = () => {
      if (epoch !== lockEpoch || document.documentElement.classList.contains(COVERED)) {
        onAbort?.();
        return;
      }
      const modal = document.querySelector("dialog:modal");
      if (modal) {
        let done = false;
        const next = () => {
          if (done) return;
          done = true;
          modal.removeEventListener("close", next);
          observer.disconnect();
          attempt();
        };
        const observer = new MutationObserver(() => {
          if (!modal.isConnected || !modal.open) next();
        });
        observer.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["open"] });
        modal.addEventListener("close", next, { once: true });
      } else show();
    };
    attempt();
  }

  function noteServerTurns(account = state) {
    if (!account || !Number.isFinite(account.completed_turns)) return;
    if (baseServerTurns === null) baseServerTurns = account.completed_turns;
    if (account.completed_turns > maxServerTurns) maxServerTurns = account.completed_turns;
  }

  function effectiveCompletedTurns(account = state) {
    const reported = account && Number.isFinite(account.completed_turns) ? account.completed_turns : 0;
    const base = baseServerTurns ?? reported;
    return Math.max(maxServerTurns, reported, base + completedTurns);
  }

  function shouldDeferFirstOffer(account = state) {
    if (!account || hasLock(account)) return false;
    if (account.personal_device !== true) return false;
    return effectiveCompletedTurns(account) < PERSONAL_OFFER_AFTER_TURNS;
  }

  async function showOffer() {
    const first = !hasLock();
    if (first && shouldDeferFirstOffer()) {
      deferredPersonalOffer = true;
      return;
    }
    if (first && offerWaitingForModal) return;
    deferredPersonalOffer = false;
    proved = false;
    await readerKnown;
    if (!first && (deviceChoice() !== null || (state.pin_set && !reader))) return;
    const laterKey = first ? OFFER_LATER_KEY : OFFER_LATER_KEY + ".here";
    if (Date.now() - Number(localStorage.getItem(laterKey) || 0) < OFFER_LATER_MS) return;
    const [title, body] = first ? ["offer_title", reader ? "offer_body" : "offer_body_pin"]
      : state.pin_set ? ["device_title", "device_body"]
        : reader ? ["here_title", "here_body"] : ["here_title_pin", "here_body_pin"];
    const later = () => {
      // Without a reader there is no menu entry to change one's mind with, so that offer returns.
      if (first || !reader) localStorage.setItem(laterKey, String(Date.now()));
      else remember(OFF);
      closeSheet();
    };
    const children = [element("p", { text: t(body) })];
    if (reader) children.push(button("therapy-lock-offer-passkey", t("offer_passkey"), registerPasskey, "is-primary"));
    if (!state.pin_set) children.push(pinForm("therapy-lock-offer-pin", !reader));
    children.push(button("therapy-lock-offer-later", t("later"), later, "is-quiet"));
    if (first) offerWaitingForModal = true;
    afterModals(() => {
      if (first) {
        offerWaitingForModal = false;
        if (!hasLock() && !shouldDeferFirstOffer() && !sheet && !document.querySelector("dialog:modal")) {
          openSheet("therapy-lock-offer", t(title), children);
        }
      } else if (!sheet && !document.querySelector("dialog:modal")) {
        openSheet("therapy-device-offer", t(title), withCrisisButton(children), false, later);
      }
    }, () => {
      if (first) offerWaitingForModal = false;
    });
  }

  let offerWaitingForModal = false;

  function maybeReleaseDeferredOffer() {
    if (!deferredPersonalOffer || !state || state.locked || hasLock()) return;
    if (document.visibilityState !== "visible" || document.documentElement.classList.contains(COVERED)) return;
    if (shouldDeferFirstOffer()) return;
    deferredPersonalOffer = false;
    void showOffer();
  }

  document.addEventListener("therapy:turn-complete", () => {
    completedTurns += 1;
    maybeReleaseDeferredOffer();
  });

  document.addEventListener("therapy:device-sharing", (event) => {
    if (!state) return;
    const shared = event?.detail?.shared === true;
    state = Object.assign({}, state, { personal_device: !shared });
    if (shared) {
      tabs?.postMessage("device-shared");
      maybeReleaseDeferredOffer();
    }
  });

  async function apply(body) {
    if (accountTransition) return;
    if (typeof body.owner_generation === "string") gate.ownerGeneration = body.owner_generation;
    if (typeof body.account_id === "string" && body.account_id && !confirmAccount(body.account_id)) return;
    state = body;
    noteServerTurns(body);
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
      if (wasCovered && (proved || !hasLock()) && !document.documentElement.classList.contains(COVERED)) await showOffer();
    } catch {
      if (lockEpoch === epoch && !state.locked) showUnreachable();
    }
  }

  const domReady = () => document.readyState !== "loading" ? Promise.resolve() :
    new Promise((resolve) => document.addEventListener("DOMContentLoaded", resolve, { once: true }));

  async function report(visible, returning) {
    if (!hasLock()) return;
    const seq = ++presenceSeq;
    if (!visible) {
      lastBackgroundActivityAt = 0;
      cancelReturningReport();
      cancelBackgroundActivityReport();
      stopHeartbeat();
      if (pendingDiscard) closeSheet();
      obscure();
      const epoch = lockEpoch;
      api("POST", "/api/auth/presence", { visible: false, tab: TAB, seq }, { keepalive: true })
        .then(async (response) => {
          if (accountTransition || epoch !== lockEpoch) return;
          if (response.status === 401) return signIn();
          if (response.ok) {
            const body = await response.json();
            if (accountTransition || epoch !== lockEpoch) return;
            if (body.locked) lockedByServer();
          }
        })
        .catch(() => {});
      return;
    }
    let controller = null;
    if (returning) {
      cancelReturningReport();
      controller = new AbortController();
      returningReport = controller;
    }
    // A resumed app reuses its document, including the finished splash.
    let startedGlow = false;
    const glow = returning && setTimeout(() => {
      if (returningReport === controller && !controller.signal.aborted &&
          document.visibilityState === "visible" && document.documentElement.classList.contains(COVERED) &&
          !sheet?.matches(":modal") && !onboardingActive) {
        const launch = document.querySelector(".launch[data-launch=ready]");
        if (launch) {
          launch.setAttribute("data-launch", "pending");
          startedGlow = true;
        }
      }
    }, 250);
    const active = usedSince;
    usedSince = false;
    if (active) lastUseReport = Date.now();
    const epoch = lockEpoch;
    try {
      const response = await api(
        "POST",
        "/api/auth/presence",
        { visible: true, tab: TAB, active, seq },
        returning
          ? {
            timeouts: [RESUME_TIMEOUT_MS, RESUME_RETRY_TIMEOUT_MS],
            retryStatuses: TRANSIENT_RESUME_STATUSES,
            retryDelays: RESUME_FAST_RETRY_DELAYS_MS,
            signal: controller.signal,
          }
          : { timeouts: [HEARTBEAT_TIMEOUT_MS] },
      );
      if (controller?.signal.aborted || accountTransition) return;
      if (response.status === 401) return signIn();
      if (response.ok) {
        const body = await response.json();
        if (controller?.signal.aborted || accountTransition) return;
        needsPresenceSync = false;
        // An answer to a request sent before a Lock press must not reopen the app.
        if (epoch === lockEpoch) await apply(body);
        return;
      }
    } catch (_) {
      /* offline: the server locks on its own clock */
    } finally {
      if (glow) clearTimeout(glow);
      if (controller && returningReport === controller) returningReport = null;
      if (startedGlow && controller?.signal.aborted && document.visibilityState !== "visible") {
        finishLaunch();
      }
    }
    if (returning && !controller.signal.aborted && !accountTransition &&
        epoch === lockEpoch && document.visibilityState === "visible") {
      needsPresenceSync = true;
      showUnreachable();
    }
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

  gate.hasLock = () => hasLock();
  gate.lockAfterSeconds = () => Number(state?.lock_after_seconds) || 300;
  gate.noteBackgroundActivity = () => {
    if (!hasLock() || !state || state.locked || accountTransition) return;
    if (document.visibilityState !== "hidden") return;
    const now = Date.now();
    if (now - lastBackgroundActivityAt < USE_REPORT_MS) return;
    lastBackgroundActivityAt = now;
    cancelBackgroundActivityReport();
    const controller = new AbortController();
    backgroundActivityReport = controller;
    const seq = ++presenceSeq;
    const epoch = lockEpoch;
    void api(
      "POST",
      "/api/auth/presence",
      { visible: false, tab: TAB, active: true, seq },
      { timeouts: [HEARTBEAT_TIMEOUT_MS], signal: controller.signal },
    ).then(async (response) => {
      if (controller.signal.aborted || accountTransition || epoch !== lockEpoch) return;
      if (response.status === 401) return signIn();
      if (response.ok) {
        const body = await response.json();
        if (controller.signal.aborted || accountTransition || epoch !== lockEpoch) return;
        if (body.locked) lockedByServer();
      }
    }).catch(() => {
      /* offline: the server enforces its own lock clock */
    }).finally(() => {
      if (backgroundActivityReport === controller) backgroundActivityReport = null;
    });
  };
  gate.enforceBackgroundLock = () => {
    if (!hasLock() || !state || state.locked || accountTransition) return false;
    lockedByServer();
    return true;
  };

  for (const kind of ["pointerdown", "keydown", "touchstart"]) {
    document.addEventListener(kind, used, { capture: true, passive: true });
  }

  document.addEventListener("visibilitychange", () => {
    const visible = document.visibilityState === "visible";
    // Coming back to the lock screen counts as a new one, unless its own request sent the page away.
    if (!visible && !asking) asked = false;
    if (visible && !hasLock() && state && !state.locked && document.documentElement.classList.contains(COVERED)) {
      void apply(state);
      return;
    }
    if (visible && deferredPersonalOffer && !hasLock() && state && !state.locked) {
      maybeReleaseDeferredOffer();
      if (deferredPersonalOffer) void refresh();
    } else if (visible) {
      maybeReleaseDeferredOffer();
    }
    void report(visible, visible);
  });

  // Another window of this browser set a lock up, changed device sharing, or took one away.
  async function refresh() {
    const epoch = lockEpoch;
    const response = await api("GET", "/api/auth/me", undefined, { timeouts: [HEARTBEAT_TIMEOUT_MS] }).catch(() => null);
    if (!response?.ok) {
      maybeReleaseDeferredOffer();
      return;
    }
    const body = await response.json();
    if (state && epoch === lockEpoch) {
      await apply(body);
      maybeReleaseDeferredOffer();
    }
  }

  if (tabs) {
    tabs.addEventListener("message", (event) => {
      if (event.data === "signed-out") return signIn();
      if (event.data === "locks-changed") return void refresh();
      if (event.data === "device-shared") {
        if (state) state = Object.assign({}, state, { personal_device: false });
        maybeReleaseDeferredOffer();
        return void refresh();
      }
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

  async function check({ syncPresence = false } = {}) {
    cancelReturningReport();
    activeCheck?.abort();
    const controller = new AbortController();
    const { signal } = controller;
    activeCheck = controller;
    showChecking();
    const epoch = lockEpoch;
    let response = null;
    let body = null;
    try {
      try {
        response = await api("GET", "/api/auth/me", undefined, {
          timeouts: [ME_TIMEOUT_MS, ME_RETRY_TIMEOUT_MS],
          signal,
        });
        if (response.ok) body = await response.json();
      } catch (_) {
        response = null;
      }
      await domReady();
      if (signal.aborted || accountTransition || epoch !== lockEpoch) return;
      if (response && response.status === 401) return signIn();
      // A server without the account routes runs with accounts off: today's app.
      if (response && (response.status === 404 || (body && body.mode === "legacy"))) {
        if (!confirmAccount(null)) return;
        allowPrivateRequests();
        closeSheet();
        return uncover();
      }
      if (!body || body.mode !== "required" || !body.signed_in) return showUnreachable();
      // A new installed window must not inherit the previous window's grace period. A sign-in made in
      // this window has just proved more, and may be the only way in on this device.
      if (installedLaunch && !sameWindow && !freshSignIn && hasLock(body) && !body.locked) {
        try {
          const locked = await api("POST", "/api/auth/lock", undefined, {
            timeouts: [LOCK_TIMEOUT_MS, LOCK_RETRY_TIMEOUT_MS],
            signal,
          });
          if (signal.aborted || accountTransition || epoch !== lockEpoch) return;
          if (locked.status === 401) return signIn();
          if (!locked.ok || (await locked.json()).locked !== true) return showUnreachable();
        } catch {
          if (signal.aborted || accountTransition || epoch !== lockEpoch) return;
          return showUnreachable();
        }
        if (signal.aborted || accountTransition || epoch !== lockEpoch) return;
        body.locked = true;
        tabs?.postMessage("locked");
      }
      if (typeof body.owner_generation === "string") gate.ownerGeneration = body.owner_generation;
      if (typeof body.account_id === "string" && body.account_id && !confirmAccount(body.account_id)) return;
      if (installedLaunch) {
        if (!body.locked) allowPrivateRequests();
        // The PIN shows as soon as it can: the glow never holds it back.
        await domReady();
        if (signal.aborted || accountTransition || epoch !== lockEpoch) return;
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
      if (syncPresence && !signal.aborted && !accountTransition && epoch === lockEpoch
          && hasLock() && !state?.locked && document.visibilityState === "visible") {
        needsPresenceSync = false;
        void report(true, false);
      }
    } finally {
      if (activeCheck === controller) activeCheck = null;
    }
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
    needsPresenceSync = false;
    cancelReturningReport();
    activeCheck?.abort();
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
    deferredPersonalOffer = false;
    offerWaitingForModal = false;
    baseServerTurns = null;
    maxServerTurns = 0;
    completedTurns = 0;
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
