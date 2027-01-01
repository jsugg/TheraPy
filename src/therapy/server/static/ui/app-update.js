(() => {
  "use strict";

  const RELOAD_KEY = "therapy.sw.autoReload";
  const HIDDEN_MS = 60_000;
  const UPDATE_INTERVAL_MS = 5 * 60_000;
  const VERSION_REPLY_MS = 350;
  const SERVER_TIMEOUT_MS = 3000;
  const ACTIVATION_TIMEOUT_MS = 15_000;
  const CATCH_UP_TIMEOUT_MS = 12_000;
  const CONNECT_DEFER_MS = 5000;
  const LEGACY_SHELL = /^therapy-shell-v\d+$/;
  const MANIFEST_SHELL = /^therapy-shell-[a-f0-9]{64}$/;

  let config;
  let hadController = false;
  let pageShellVersion = null;
  let targetVersion = null;
  let versionRevision = 0;
  let hiddenAt = null;
  let wake = null;
  let registration;
  let registering;
  let waitingWorker;
  let waitingVersion = null;
  let lastUpdateAt = -Infinity;
  let checkingWorker = false;
  let preflighting = false;
  let reloading = false;
  let legacyControllerUpdateNeeded = false;
  let explicitReload = false;
  let notice;
  let checkedInstalledUpdate = false;
  const announced = new Set();
  const guards = new Set();

  const visible = () => document.visibilityState === "visible";
  const covered = () => document.documentElement.classList.contains("therapy-covered");
  const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  function registerGuard(guard) {
    if (typeof guard !== "function") throw new TypeError("Update guard must be a function");
    guards.add(guard);
    offerUpdate();
    return () => {
      guards.delete(guard);
      offerUpdate();
    };
  }

  function blocked() {
    if (covered() || document.querySelector("dialog[open], [data-therapy-onboarding]:not(dialog):not([hidden])")) return true;
    for (const guard of guards) {
      try {
        if (guard()) return true;
      } catch {
        return true;
      }
    }
    return false;
  }

  window.AppUpdate = Object.freeze({
    start, ensureRegistration, isAvailable, applyManualRefresh, registerGuard, recheck: offerUpdate,
  });

  // The worker writes notifications with no page open and cannot read localStorage.
  // It follows the device language, so only a different choice is kept for it.
  function shareLanguage() {
    const store = "therapy-app-language";
    const device = String(navigator.language).toLowerCase().split(/[-_]/)[0];
    const shared = I18n.locale() === device
      ? window.caches?.delete(store)
      : window.caches?.open(store).then((cache) => cache.put("/app-language", new Response(I18n.locale())));
    shared?.catch(() => {});
  }

  function start(options) {
    const worker = navigator.serviceWorker;
    if (config || !worker?.register) return;
    config = options;
    hadController = Boolean(worker.controller);
    pageShellVersion = document.querySelector('meta[name="therapy-shell-version"]')?.content || null;
    const navType = performance.getEntriesByType?.("navigation")?.[0]?.type;
    explicitReload = navType === "reload" && !window.TherapyAccountGate?.isOwnReload?.();
    shareLanguage();
    document.addEventListener("therapy:ui-language", shareLanguage);

    worker.addEventListener?.("controllerchange", () => { void queryController(); });
    worker.addEventListener?.("message", (event) => {
      if (event.data?.type === "sw_activated") acceptVersion(event.data.version);
    });
    document.addEventListener("visibilitychange", () => {
      if (!visible()) markHidden();
      else if (hiddenAt !== null) beginWake();
    });
    window.addEventListener("pagehide", markHidden);
    window.addEventListener("pageshow", (event) => {
      if (event.persisted && visible()) beginWake();
    });
    document.addEventListener("therapy:uncovered", refreshWaitingHome);
    document.addEventListener("therapy:covered", offerUpdate);
    document.addEventListener("close", offerUpdate, true);
    window.addEventListener("hashchange", offerUpdate);
    new MutationObserver(offerUpdate).observe(document.body, {
      subtree: true, attributes: true, attributeFilter: ["open", "data-therapy-onboarding", "hidden"],
    });

    if (!visible()) markHidden();
    void queryController().then(offerUpdate);
    void registerWorker().catch(() => {});
  }

  function registerWorker() {
    if (registering) return registering;
    registering = navigator.serviceWorker.register("/sw.js").then(
      result => {
        registration = result;
        config.reportRegistration("success");
        registration.addEventListener?.("updatefound", watchInstalling);
        watchInstalling();
        void queryWaiting();
        if (legacyControllerUpdateNeeded) {
          legacyControllerUpdateNeeded = false;
          void registration.update?.().catch(() => {});
        }
        return registration;
      },
      error => {
        config.reportRegistration("error");
        throw error;
      },
    ).finally(() => { registering = null; });
    return registering;
  }

  // register() resolves before the install finishes. A failed first install
  // can also remove the registration while the page stays open.
  async function ensureRegistration() {
    const signal = AbortSignal.timeout(120_000);
    const timeout = new Promise((_, reject) => {
      signal.addEventListener("abort", () => reject(signal.reason), { once: true });
    });
    const current = await Promise.race([navigator.serviceWorker.getRegistration(), timeout]);
    const result = current?.active || current?.installing || current?.waiting
      ? current : await Promise.race([registerWorker(), timeout]);
    const worker = result.active || result.installing || result.waiting;
    if (!worker) throw new Error("No service worker");
    await Promise.race([new Promise((resolve, reject) => {
      const check = () => {
        if (worker.state === "activated") resolve();
        else if (worker.state === "redundant") reject(new Error("Service worker install failed"));
        else return;
        worker.removeEventListener("statechange", check);
      };
      worker.addEventListener("statechange", check, { signal });
      check();
    }), timeout]);
    return result;
  }

  function isLegacyControllerForHashedPage(version) {
    return typeof pageShellVersion === "string"
      && MANIFEST_SHELL.test(pageShellVersion)
      && typeof version === "string"
      && LEGACY_SHELL.test(version);
  }

  function isAvailable() {
    return Boolean(hadController && targetVersion && pageShellVersion && targetVersion !== pageShellVersion);
  }

  function acceptVersion(version) {
    if (!hadController || typeof version !== "string" || !version) return;
    if (isLegacyControllerForHashedPage(version)) {
      if (registration?.update) void registration.update().catch(() => {});
      else legacyControllerUpdateNeeded = true;
      return;
    }
    versionRevision += 1;
    if (targetVersion !== version) {
      notice?.cancel();
      notice = null;
      targetVersion = version;
    }
    offerUpdate();
  }

  async function queryWorker(worker, message, timeoutMs = VERSION_REPLY_MS) {
    if (!worker?.postMessage || typeof MessageChannel === "undefined") return;
    const { port1, port2 } = new MessageChannel();
    let timeout;
    try {
      return await new Promise((resolve) => {
        timeout = setTimeout(resolve, timeoutMs);
        port1.onmessage = (event) => resolve(event.data);
        worker.postMessage(message, [port2]);
      });
    } catch {
      return undefined;
    } finally {
      clearTimeout(timeout);
      port1.close();
    }
  }

  async function queryWaiting() {
    const worker = registration?.waiting;
    if (!worker || !navigator.serviceWorker.controller) return;
    const response = await queryWorker(worker, { type: "sw_version" }, SERVER_TIMEOUT_MS);
    if (registration.waiting !== worker || typeof response?.version !== "string") return;
    // A first visit can be claimed and then receive its next release without navigating.
    hadController = true;
    const newlyWaiting = waitingWorker !== worker;
    waitingWorker = worker;
    waitingVersion = response.version;
    if (newlyWaiting) refreshWaitingHome();
    acceptVersion(response.version);
  }

  // Installation can finish after the wake check, or while the account is locked.
  function refreshWaitingHome() {
    if (waitingWorker && visible() && !blocked() && config.isEmptyHome?.()) beginWake();
    else offerUpdate();
  }

  function watchInstalling() {
    const installing = registration?.installing;
    installing?.addEventListener?.("statechange", () => {
      // The controller may have restarted since the window reported its shell.
      if (installing.state === "installed") void queryController();
    });
  }

  async function queryController() {
    const controller = navigator.serviceWorker?.controller;
    if (!controller) return;
    const revision = versionRevision;
    const response = await queryWorker(controller, { type: "sw_version", pageVersion: pageShellVersion });
    if (navigator.serviceWorker?.controller === controller && versionRevision === revision && !registration?.waiting) {
      acceptVersion(response?.version);
    }
    if (registration?.waiting) await queryWaiting();
    else if (navigator.serviceWorker?.controller === controller) return response?.version;
  }

  async function waitForLatestWorker(expectedShell) {
    if (!registration?.update || typeof expectedShell !== "string" || !expectedShell) return;
    const matchesExpected = async (worker) => {
      if (!worker) return false;
      const reply = await queryWorker(worker, { type: "sw_version" });
      return reply?.version === expectedShell;
    };
    try {
      await registration.update();
    } catch {
      return;
    }
    if (registration.waiting && registration.waiting !== waitingWorker) {
      await queryWaiting();
      if (waitingVersion === expectedShell) return;
    }
    const installing = registration.installing;
    if (!installing) return;
    await new Promise((resolve) => {
      const done = () => {
        clearTimeout(timeout);
        installing.removeEventListener?.("statechange", check);
        resolve();
      };
      const check = () => {
        if (installing.state === "installed" || installing.state === "activated" || installing.state === "redundant") {
          done();
        }
      };
      const timeout = setTimeout(done, CATCH_UP_TIMEOUT_MS);
      installing.addEventListener?.("statechange", check);
      check();
    });
    if (registration.waiting) {
      await queryWaiting();
      if (waitingVersion === expectedShell) return;
    }
    if (await matchesExpected(navigator.serviceWorker?.controller)) {
      waitingWorker = undefined;
      waitingVersion = null;
      acceptVersion(expectedShell);
    }
  }

  function activateWaiting(worker) {
    // The worker can activate before its message reply arrives, or outlive the reply port.
    return new Promise((resolve) => {
      const done = (outcome) => {
        clearTimeout(timeout);
        worker.removeEventListener?.("statechange", check);
        resolve(outcome);
      };
      const check = () => {
        if (worker.state === "activated") done("ok");
        if (worker.state === "redundant") done("failed");
      };
      const timeout = setTimeout(() => done("failed"), ACTIVATION_TIMEOUT_MS);
      worker.addEventListener?.("statechange", check);
      void queryWorker(worker, { type: "SKIP_WAITING" }, ACTIVATION_TIMEOUT_MS).then((response) => {
        if (response?.reason === "other_tabs") return done("other_tabs");
        if (response?.accepted === false) return done("failed");
        check();
      });
    });
  }

  function markHidden() {
    hiddenAt ??= Date.now();
    wake = null;
  }

  function beginWake() {
    if (wake) return;
    const foreground = { longAbsence: hiddenAt !== null && Date.now() - hiddenAt >= HIDDEN_MS };
    hiddenAt = null;
    wake = foreground;
    void resume(foreground);
  }

  async function resume(foreground) {
    try {
      // Let the app resume calls, acknowledge visible answers and check presence first.
      await delay(0);
      if (wake !== foreground || !visible()) return;
      void checkForWorkerUpdate();
      await queryController();
      if (wake !== foreground || !visible() || !isAvailable()) return;
      if (covered() && window.TherapyAccountGate?.settled && !document.querySelector("[data-therapy-gate]")) {
        await waitForUncover();
      }
      await refresh(foreground);
    } finally {
      if (wake === foreground) wake = null;
      offerUpdate();
    }
  }

  function waitForUncover() {
    return new Promise((resolve) => {
      const finish = () => {
        clearTimeout(timeout);
        document.removeEventListener("therapy:uncovered", finish);
        resolve();
      };
      const timeout = setTimeout(finish, SERVER_TIMEOUT_MS);
      document.addEventListener("therapy:uncovered", finish);
    });
  }

  async function checkForWorkerUpdate() {
    const allowed = () => visible() && navigator.onLine !== false && !navigator.connection?.saveData
      && Date.now() - lastUpdateAt >= UPDATE_INTERVAL_MS;
    if (checkingWorker || !allowed()) return;
    checkingWorker = true;
    try {
      const attempt = config.getConnectionAttempt();
      if (attempt) {
        const defer = delay(CONNECT_DEFER_MS);
        await (attempt.promise ? Promise.race([attempt.promise.catch(() => {}), defer]) : defer);
      }
      if (!allowed()) return;
      lastUpdateAt = Date.now();
      if (!registration || (navigator.serviceWorker.getRegistration && !await navigator.serviceWorker.getRegistration())) {
        await registerWorker();
      } else {
        await registration.update?.();
      }
      await queryWaiting();
    } catch {
      // A subsequent foreground can check again after the normal interval.
    } finally {
      checkingWorker = false;
    }
  }

  async function announceInstalledUpdate() {
    if (checkedInstalledUpdate || !hadController || !pageShellVersion || blocked()) return;
    checkedInstalledUpdate = true;
    try {
      if (!await caches.has(pageShellVersion)) return;
      const cache = await caches.open(pageShellVersion);
      if (!await cache.delete("/.therapy-updated")) return;
    } catch {
      return;
    }
    feedback("updateApplied", "app-updated");
  }

  function offerUpdate() {
    if (!visible() || wake || reloading || !window.Toast || !window.I18n) return;
    if (!isAvailable()) {
      void announceInstalledUpdate();
      return;
    }
    if (blocked()) {
      if (notice) {
        notice.cancel();
        notice = null;
        announced.delete(targetVersion);
      }
      return;
    }
    if (announced.has(targetVersion)) return;
    announced.add(targetVersion);
    notice = window.Toast.show({
      message: window.I18n.t("updateReady"),
      undoLabel: window.I18n.t("refreshApp"),
      duration: 8000,
      noticeKey: "app-update",
      onUndo: applyManualRefresh,
      onError: window.Toast.reportFailure,
    });
  }

  function canAutoReload(target, commit = false) {
    try {
      const stored = JSON.parse(sessionStorage.getItem(RELOAD_KEY) ?? "null");
      const at = Date.now();
      if (stored && (stored.target === target || at - stored.at < HIDDEN_MS)) return false;
      if (commit) sessionStorage.setItem(RELOAD_KEY, JSON.stringify({ target, at }));
      return true;
    } catch {
      return false;
    }
  }

  async function fetchServerShell() {
    try {
      const response = await fetch("/api/version", {
        cache: "no-store",
        signal: AbortSignal.timeout(SERVER_TIMEOUT_MS),
      });
      if (!response.ok) return null;
      const { shell } = await response.json();
      return typeof shell === "string" && shell.length > 0 && shell !== pageShellVersion ? shell : null;
    } catch {
      return null;
    }
  }

  function feedback(key, noticeKey) {
    window.Toast?.show({ message: window.I18n.t(key), noticeKey });
  }

  function applyManualRefresh() {
    return refresh(null);
  }

  async function refresh(foreground) {
    if (preflighting || reloading || !isAvailable()) return;
    let target = targetVersion;
    const manual = foreground === null;
    const failed = () => { if (manual) feedback("requestFailed", "request-failed-update"); };
    const safe = () => manual
      ? config.isSafeToRefresh()
      : wake === foreground && (foreground.longAbsence || config.isEmptyHome()) && config.isSafeToAutoRefresh();
    const updateFailed = () => { if (manual) feedback("updateRetryNotice", "app-update-retry"); };
    const ready = (serverShell) => {
      if (!visible() || blocked()) return false;
      if (targetVersion === serverShell) target = serverShell;
      if (targetVersion !== target) {
        updateFailed();
        return false;
      }
      if (safe()) return true;
      if (manual) feedback("updateBusyNotice", "app-update-busy");
      return false;
    };

    if (blocked()) return;
    if (manual) notice?.cancel();
    if (!config.hasNetwork()) return failed();
    if (!ready()) return;
    const heldByLock = !explicitReload && Boolean(window.TherapyAccountGate?.holdsUpdate?.());
    if (!manual && (heldByLock || !canAutoReload(target))) return;

    preflighting = true;
    let progress;
    const timer = manual && setTimeout(() => {
      if (visible() && !blocked()) progress = window.Toast?.show({
        message: window.I18n.t("updateInProgress"), noticeKey: "app-updating", duration: ACTIVATION_TIMEOUT_MS,
      });
    }, 500);
    try {
      const serverShell = await fetchServerShell();
      if (!serverShell || !config.hasNetwork()) return failed();
      // The foreground install can overtake either the fetch or its worker version reply.
      if (registration?.waiting && registration.waiting !== waitingWorker) await queryWaiting();
      if (!ready(serverShell)) return;
      if (waitingWorker && registration?.waiting === waitingWorker && waitingVersion && serverShell !== waitingVersion) {
        await waitForLatestWorker(serverShell);
        if (!ready(serverShell)) return;
      }
      if (registration?.waiting) {
        const worker = registration.waiting;
        if (worker !== waitingWorker) return updateFailed();
        let outcome = await activateWaiting(worker);
        if (outcome === "failed" && worker.state === "redundant") {
          // Follow one replacement, only if it is the release the server just confirmed.
          const activeVersion = await queryController();
          if (registration.waiting && registration.waiting !== worker &&
              registration.waiting === waitingWorker && waitingVersion === serverShell) {
            if (!ready(serverShell)) return;
            outcome = await activateWaiting(waitingWorker);
          } else if (!registration.waiting && activeVersion === serverShell) {
            outcome = "ok";
          }
        }
        if (outcome === "other_tabs") {
          if (manual) feedback("updateOtherTabsNotice", "app-update-other-tabs");
          return;
        }
        if (outcome !== "ok") return updateFailed();
        waitingWorker = undefined;
        waitingVersion = null;
        if (!ready(serverShell)) return;
      }
      if (!manual && !canAutoReload(target, true)) return;
      reloading = true;
      void config.flushTelemetry();
      if (window.TherapyAccountGate?.reload) window.TherapyAccountGate.reload();
      else location.reload();
    } finally {
      clearTimeout(timer);
      progress?.cancel();
      preflighting = false;
    }
  }
})();
