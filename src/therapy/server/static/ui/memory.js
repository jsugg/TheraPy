(() => {
  "use strict";

  const tabs = [];
  const panels = [];

  window.MemorySurface = Object.freeze({ init, select });

  function init() {
    if (tabs.length) return;
    tabs.push(...document.querySelectorAll("[data-memory-tab]"));
    panels.push(...document.querySelectorAll("[data-memory-panel]"));
    for (const tab of tabs) {
      tab.addEventListener("click", () => select(tab.dataset.memoryTab));
      tab.addEventListener("keydown", onTabKeydown);
    }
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
