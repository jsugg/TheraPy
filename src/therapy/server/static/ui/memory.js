(() => {
  "use strict";

  const tabs = [];
  const panels = [];

  let view = null;
  const controls = document.createElement("div");
  const toggle = document.createElement("button");
  const status = document.createElement("span");

  window.MemorySurface = Object.freeze({ init, select, setClaims, statement, clearTranslations, bindPushSettings });

  I18n.extend({
    en: {
      pushSettings: "Settings", pushSetupFailed: "Couldn’t turn on notifications. Please try again.",
      pushPermissionGranted: "Your browser allows notifications. Turn them on here to finish setup.",
      pushServerUnavailable: "Push notifications are unavailable on this server. You’ll see check-ins when you open the app.",
      translateMemories: "Translate memories", memoryOriginals: "Show originals",
      translationCount_one: "Translate {count} item?", translationCount_other: "Translate {count} items?",
      translateNotice: "Your account’s AI provider will translate the memories and relationships in this list into English. This may use credits. The originals stay unchanged.",
      translatingMemories: "Translating…", translatedMemories: "AI translation · Check the original before saving.",
      translationFailed: "Couldn’t translate. The originals are still here.",
    },
    pt: {
      pushSettings: "Ajustes", pushSetupFailed: "Não foi possível ativar as notificações. Tente de novo.",
      pushPermissionGranted: "O navegador permite notificações. Ative-as aqui para concluir a configuração.",
      pushServerUnavailable: "As notificações estão indisponíveis neste servidor. Você verá os check-ins ao abrir o app.",
      translateMemories: "Traduzir memórias", memoryOriginals: "Ver originais",
      translationCount_one: "Traduzir {count} item?", translationCount_other: "Traduzir {count} itens?",
      translateNotice: "O provedor de IA da sua conta vai traduzir as memórias e relações desta lista para o português. Isso pode consumir créditos. Os originais serão preservados.",
      translatingMemories: "Traduzindo…", translatedMemories: "Tradução por IA · Confira o original antes de salvar.",
      translationFailed: "Não foi possível traduzir. Os originais continuam aqui.",
    },
    es: {
      pushSettings: "Ajustes", pushSetupFailed: "No se pudieron activar las notificaciones. Inténtalo de nuevo.",
      pushPermissionGranted: "Tu navegador permite las notificaciones. Actívalas aquí para terminar la configuración.",
      pushServerUnavailable: "Las notificaciones no están disponibles en este servidor. Verás los mensajes de seguimiento al abrir la app.",
      translateMemories: "Traducir recuerdos", memoryOriginals: "Ver originales",
      translationCount_one: "¿Traducir {count} elemento?", translationCount_other: "¿Traducir {count} elementos?",
      translateNotice: "El proveedor de IA de tu cuenta traducirá al español los recuerdos y las relaciones de esta lista. Puede consumir créditos. Se conservarán los originales.",
      translatingMemories: "Traduciendo…", translatedMemories: "Traducción por IA · Comprueba el original antes de guardar.",
      translationFailed: "No se pudo traducir. Aún puedes ver los originales.",
    },
  });

  function statement(claim) {
    return (view?.show && view.translations?.get(claim)) || claim.statement;
  }

  function display(show, message = "") {
    view.show = show;
    toggle.disabled = false;
    toggle.textContent = I18n.t(show ? "memoryOriginals" : "translateMemories");
    status.textContent = message ? I18n.t(message) : "";
    const names = new Map(view.payload.nodes.map(node => [node.id, statement(node)]));
    for (const item of document.querySelectorAll("#memory-panel-memories [data-claim-id]")) {
      if (item.inert) continue;
      const claim = view.claims.get(item.dataset.claimKind + ":" + item.dataset.claimId);
      if (!claim) continue;
      item.querySelector(".claim-statement").textContent = statement(claim);
      const link = item.querySelector(".claim-relationship");
      if (link) link.textContent = view.relationship(claim, names);
    }
    view.draw(view.payload);
  }

  function clearTranslations() {
    if (view?.show) display(false);
    view = null;
    controls.hidden = true;
  }

  function setClaims(payload, api, draw, relationship) {
    const claims = new Map();
    for (const node of payload.nodes) claims.set("node:" + node.id, node);
    for (const edge of payload.edges) claims.set("edge:" + edge.id, edge);
    view = { payload, api, draw, relationship, claims, show: false };
    toggle.textContent = I18n.t("translateMemories");
    toggle.disabled = false;
    status.textContent = "";
    controls.hidden = !claims.size;
  }

  async function translate() {
    const active = view;
    if (!active) return;
    if (active.translations) {
      display(!active.show, active.show ? "" : "translatedMemories");
      return;
    }
    const language = I18n.locale();
    const choice = await Sheet.open({
      title: I18n.plural("translationCount", active.claims.size), subtitle: I18n.t("translateNotice"),
      options: [{ id: "translate", label: I18n.t("translateMemories") }],
      cancelLabel: I18n.t("cancel"),
    });
    if (choice !== "translate" || active !== view || toggle.disabled) return;
    toggle.disabled = true;
    toggle.textContent = I18n.t("translatingMemories");
    const translations = new Map();
    const items = [...active.claims].map(([key, claim]) => ({
      kind: key.split(":")[0], id: Number(claim.id), statement: claim.statement,
    }));
    try {
      let revision;
      for (let start = 0; start < items.length;) {
        let size = 0;
        const batch = [];
        while (start < items.length && batch.length < 10) {
          size += items[start].statement.length;
          if (size > 6000) break;
          batch.push(items[start++]);
        }
        if (!batch.length) throw new Error();
        const result = await active.api("/api/graph/translations", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ language, items: batch, revision }),
        });
        if (active !== view) return;
        if (typeof result.revision !== "string" || !result.revision.trim()
            || (revision !== undefined && result.revision !== revision)) throw new Error();
        revision ??= result.revision;
        if (result.translations?.length !== batch.length) throw new Error();
        batch.forEach(({ kind, id }, index) => {
          const row = result.translations[index];
          if (row.id !== id || row.kind !== kind || !row.statement?.trim()) throw new Error();
          translations.set(active.claims.get(kind + ":" + id), row.statement);
        });
      }
      active.translations = translations;
      display(true, "translatedMemories");
    } catch {
      if (active === view) display(false, "translationFailed");
    }
  }

  document.addEventListener("therapy:ui-language", () => {
    if (!view) return;
    const { payload, api, draw, relationship } = view;
    clearTranslations();
    setClaims(payload, api, draw, relationship);
  });
  document.addEventListener("therapy:account-changed", clearTranslations);
  window.addEventListener("pagehide", clearTranslations);

  function bindPushSettings(api) {
    const panel = document.getElementById("push-panel");
    const button = document.getElementById("push-subscribe");
    const recheck = document.getElementById("push-recheck");
    const remove = document.getElementById("push-unsubscribe");
    const caption = document.getElementById("push-consequence");
    caption.setAttribute("aria-live", "polite");
    const PUSH_STATE_KEYS = {
      on: "pushStateOn", off: "pushStateOff", blocked: "pushStateBlocked",
      unsupported: "pushStateUnavailable", server: "pushStateUnavailable",
      "home-screen": "pushStateHomeScreen", unknown: "pushSettings",
    };
    const unavailable = {
      blocked: ["pushBlocked", "pushBlockedConsequence"],
      unsupported: ["pushUnavailable", "pushUnsupportedConsequence"],
      "home-screen": ["pushAddToHomeScreen", "pushHomeScreenConsequence"],
      server: ["pushStateUnavailable", "pushServerUnavailable"],
    };
    let state = "unknown";
    let prepared = null;
    let revision = 0;
    let saving = false;
    button.disabled = true;

    function browserProblem() {
      if (!("serviceWorker" in navigator) || !("PushManager" in window) || typeof Notification === "undefined") {
        const apple = /iPhone|iPad|iPod/i.test(navigator.userAgent)
          || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
        const installed = navigator.standalone || window.matchMedia?.("(display-mode: standalone)").matches;
        return apple && !installed ? "home-screen" : "unsupported";
      }
      return Notification.permission === "denied" ? "blocked" : null;
    }

    function label(element, key) {
      element.dataset.i18n = key;
      element.textContent = I18n.t(key);
    }

    function paint(next, message) {
      state = next;
      panel.dataset.state = state;
      label(document.getElementById("push-state"), PUSH_STATE_KEYS[state]);
      const [action, info] = unavailable[state] || (state === "on"
        ? ["pushEnabled", "pushOnConsequence"] : ["enablePush", "pushOffConsequence"]);
      const chrome = state === "home-screen" && /CriOS/i.test(navigator.userAgent);
      const granted = state === "off" && Notification.permission === "granted";
      label(caption, message || (chrome ? "pushHomeScreenChromeConsequence" : granted ? "pushPermissionGranted" : info));
      label(button, action);
      button.disabled = state !== "off";
      button.hidden = state === "server";
      remove.hidden = state !== "on";
      recheck.hidden = state !== "blocked" && state !== "server";
      recheck.disabled = false;
    }

    async function renderPushState() {
      if (saving) return;
      const current = ++revision;
      prepared = null;
      const problem = browserProblem();
      if (problem) return paint(problem);
      button.disabled = recheck.disabled = true;
      try {
        // Preflight before the tap. Mobile browsers require the permission prompt
        // to run in the tap itself, before any network await.
        const [key, registration] = await Promise.all([
          api("/api/push/public-key", { cache: "no-store", signal: AbortSignal.timeout(6000) }),
          navigator.serviceWorker.getRegistration?.(),
        ]);
        const applicationServerKey = urlBase64ToUint8Array(key.public_key);
        if (applicationServerKey.length !== 65 || applicationServerKey[0] !== 4) throw new Error();
        const subscription = await registration?.pushManager.getSubscription();
        if (revision !== current) return;
        prepared = { registration, applicationServerKey };
        paint(browserProblem() || (subscription ? "on" : "off"));
      } catch {
        if (revision === current) paint(browserProblem() || "server");
      }
    }

    button.addEventListener("click", async () => {
      if (saving || !prepared || state !== "off") return;
      if (browserProblem()) return renderPushState();
      const { registration, applicationServerKey } = prepared;
      const current = revision;
      saving = button.disabled = true;
      let subscription;
      try {
        if (!registration?.pushManager) return paint("server", "pushSetupFailed");
        const permission = Notification.permission === "granted"
          ? "granted" : await Notification.requestPermission();
        if (current !== revision) return;
        if (permission !== "granted") return paint(permission === "denied" ? "blocked" : "off");
        subscription = await registration.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey });
        if (current !== revision) return;
        const { endpoint, keys } = subscription.toJSON();
        const result = await api("/api/push/subscriptions", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ endpoint, p256dh: keys.p256dh, auth: keys.auth }),
          signal: AbortSignal.timeout(10000),
        });
        if (!result.subscription_id) throw new Error();
        if (current === revision) paint("on");
      } catch {
        if (current !== revision) return;
        // A browser-only subscription would otherwise look registered after reopen.
        if (subscription) await subscription.unsubscribe().catch(() => {});
        const problem = browserProblem();
        if (current === revision) paint(problem || "off", problem ? null : "pushSetupFailed");
      } finally {
        saving = false;
      }
    });

    recheck.addEventListener("click", renderPushState);
    document.addEventListener("therapy:account-changed", () => {
      ++revision;
      prepared = null;
      state = "unknown";
      button.disabled = true;
    });

    function urlBase64ToUint8Array(value) {
      const padding = "=".repeat((4 - value.length % 4) % 4);
      const raw = atob((value + padding).replace(/-/g, "+").replace(/_/g, "/"));
      return Uint8Array.from([...raw].map((character) => character.charCodeAt(0)));
    }

    // The server files a subscription under the SHA-256 of its endpoint, so turning
    // push off needs no id kept from when it was turned on.
    remove.addEventListener("click", async () => {
      remove.disabled = true;
      try {
        const registration = await navigator.serviceWorker.getRegistration();
        const subscription = registration ? await registration.pushManager.getSubscription() : null;
        if (subscription) {
          const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(subscription.endpoint));
          const id = [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
          await api(`/api/push/subscriptions/${id}`, { method: "DELETE" }).catch((error) => {
            if (error.status !== 404) throw error;
          });
          await subscription.unsubscribe();
        }
      } catch (error) {
        console.error("[push turn off failed]", error);
        Toast.show({ message: I18n.t("requestFailed"), duration: 6000, noticeKey: "request-failed" });
      } finally {
        remove.disabled = false;
        await renderPushState();
      }
    });

    return { renderPushState, knownPushState: () => browserProblem() || state, PUSH_STATE_KEYS };
  }

  function init() {
    if (tabs.length) return;
    tabs.push(...document.querySelectorAll("[data-memory-tab]"));
    panels.push(...document.querySelectorAll("[data-memory-panel]"));
    for (const tab of tabs) {
      tab.addEventListener("click", () => select(tab.dataset.memoryTab));
      tab.addEventListener("keydown", onTabKeydown);
    }
    controls.className = "memory-translation";
    controls.hidden = true;
    toggle.type = "button";
    toggle.id = "memory-translate";
    toggle.addEventListener("click", translate);
    status.id = "memory-translation-status";
    status.setAttribute("role", "status");
    controls.append(toggle, status);
    document.getElementById("review-queue-wrap")?.before(controls);
    select("memories", { focus: false });
  }

  function select(value, options = {}) {
    const selected = tabs.find((tab) => tab.dataset.memoryTab === value);
    if (!selected) return false;
    for (const tab of tabs) {
      const active = tab === selected;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
    }
    for (const panel of panels) panel.hidden = panel.dataset.memoryPanel !== value;
    if (options.focus !== false) selected.focus();
    return true;
  }

  function onTabKeydown(event) {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const current = tabs.indexOf(event.currentTarget);
    const next = event.key === "Home" ? 0
      : event.key === "End" ? tabs.length - 1
        : (current + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    select(tabs[next].dataset.memoryTab);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else init();
})();
