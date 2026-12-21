(() => {
  "use strict";

  const tabs = [];
  const panels = [];

  let view = null;
  const controls = document.createElement("div");
  const toggle = document.createElement("button");
  const status = document.createElement("span");

  window.MemorySurface = Object.freeze({ init, select, setClaims, statement, clearTranslations });

  I18n.extend({
    en: {
      translateMemories: "Translate memories", memoryOriginals: "Show originals",
      translationCount_one: "Translate {count} item?", translationCount_other: "Translate {count} items?",
      translateNotice: "Your account’s AI provider will translate the memories and relationships in this list into English. This may use credits. The originals stay unchanged.",
      translatingMemories: "Translating…", translatedMemories: "AI translation · Check the original before saving.",
      translationFailed: "Couldn’t translate. The originals are still here.",
    },
    pt: {
      translateMemories: "Traduzir memórias", memoryOriginals: "Ver originais",
      translationCount_one: "Traduzir {count} item?", translationCount_other: "Traduzir {count} itens?",
      translateNotice: "O provedor de IA da sua conta vai traduzir as memórias e relações desta lista para o português. Isso pode consumir créditos. Os originais serão preservados.",
      translatingMemories: "Traduzindo…", translatedMemories: "Tradução por IA · Confira o original antes de salvar.",
      translationFailed: "Não foi possível traduzir. Os originais continuam aqui.",
    },
    es: {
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
