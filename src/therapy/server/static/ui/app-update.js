(() => {
  "use strict";

  const RELOAD_KEY = "therapy.sw.autoReload";
  const HIDDEN_MS = 60_000;
  const UPDATE_INTERVAL_MS = 5 * 60_000;
  const VERSION_REPLY_MS = 350;
  const SERVER_TIMEOUT_MS = 3000;
  const CONNECT_DEFER_MS = 5000;

  let config;
  let hadController = false;
  let pageShellVersion = null;
  let targetVersion = null;
  let versionRevision = 0;
  let hiddenAt = null;
  let wake = null;
  let registration;
  let lastUpdateAt = -Infinity;
  let checkingWorker = false;
  let preflighting = false;
  let reloading = false;
  let notice;
  const announced = new Set();

  const visible = () => document.visibilityState === "visible";
  const covered = () => document.documentElement.classList.contains("therapy-covered");
  const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  window.AppUpdate = Object.freeze({ start, isAvailable, applyManualRefresh });

  function start(options) {
    const worker = navigator.serviceWorker;
    if (config || !worker?.register) return;
    config = options;
    hadController = Boolean(worker.controller);
    pageShellVersion = document.querySelector('meta[name="therapy-shell-version"]')?.content || null;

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
    document.addEventListener("therapy:uncovered", offerUpdate);

    if (!visible()) markHidden();
    void queryController();
    void worker.register("/sw.js").then(
      (result) => { registration = result; config.reportRegistration("success"); },
      () => config.reportRegistration("error"),
    );
  }

  function isAvailable() {
    return Boolean(hadController && targetVersion && pageShellVersion && targetVersion !== pageShellVersion);
  }

  function acceptVersion(version) {
    if (!hadController || typeof version !== "string" || !version) return;
    versionRevision += 1;
    if (targetVersion !== version) {
      notice?.cancel();
      targetVersion = version;
    }
    offerUpdate();
  }

  async function queryController() {
    const controller = navigator.serviceWorker?.controller;
    if (!hadController || !controller?.postMessage || typeof MessageChannel === "undefined") return;
    const revision = versionRevision;
    const { port1, port2 } = new MessageChannel();
    let timeout;
    try {
      const version = await new Promise((resolve) => {
        timeout = setTimeout(resolve, VERSION_REPLY_MS);
        port1.onmessage = (event) => resolve(event.data?.version);
        controller.postMessage({ type: "sw_version" }, [port2]);
      });
      if (navigator.serviceWorker?.controller === controller && versionRevision === revision) {
        acceptVersion(version);
      }
    } catch {
      // An older or retiring worker may have no version to report.
    } finally {
      clearTimeout(timeout);
      port1.close();
    }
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
    if (checkingWorker || !registration?.update || !allowed()) return;
    checkingWorker = true;
    try {
      const attempt = config.getConnectionAttempt();
      if (attempt) {
        const defer = delay(CONNECT_DEFER_MS);
        await (attempt.promise ? Promise.race([attempt.promise.catch(() => {}), defer]) : defer);
      }
      if (!allowed()) return;
      lastUpdateAt = Date.now();
      await registration.update();
    } catch {
      // A subsequent foreground can check again after the normal interval.
    } finally {
      checkingWorker = false;
    }
  }

  function offerUpdate() {
    if (!isAvailable() || !visible() || covered() || wake || reloading
        || announced.has(targetVersion) || !window.Toast || !window.I18n) return;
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

  async function serverHasNewShell() {
    try {
      const response = await fetch("/api/version", {
        cache: "no-store",
        signal: AbortSignal.timeout(SERVER_TIMEOUT_MS),
      });
      if (!response.ok) return false;
      const { shell } = await response.json();
      return typeof shell === "string" && shell.length > 0 && shell !== pageShellVersion;
    } catch {
      return false;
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
    const target = targetVersion;
    const manual = foreground === null;
    const failed = () => { if (manual) feedback("requestFailed", "request-failed-update"); };
    const safe = () => visible() && (manual
      ? config.isSafeToRefresh()
      : wake === foreground && (foreground.longAbsence || config.isEmptyHome()) && config.isSafeToAutoRefresh());
    const busy = () => { if (manual) feedback("updateBusyNotice", "app-update-busy"); };

    if (!config.hasNetwork()) return failed();
    if (!safe()) return busy();
    if (!manual && !canAutoReload(target)) return;

    preflighting = true;
    try {
      if (!await serverHasNewShell() || !config.hasNetwork()) return failed();
      if (targetVersion !== target || !safe()) return busy();
      if (!manual && !canAutoReload(target, true)) return;
      reloading = true;
      void config.flushTelemetry();
      location.reload();
    } finally {
      preflighting = false;
    }
  }
})();
