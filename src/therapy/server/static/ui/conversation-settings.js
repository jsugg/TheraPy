(() => {
  "use strict";

  const LABELS = {
    voice_timing: { quick: "voiceQuick", normal: "voiceNormal", patient: "voicePatient", extra_patient: "voiceExtraPatient" },
    voice_speed: { "0.85": "voiceSlow", "1": "voiceNormal", "1.15": "voiceFast" },
    reading_comfort: { normal: "voiceNormal", spacious: "readingSpacious" },
  };
  const controls = [
    { id: "voice", field: "voice_timing", label: "voiceTiming", description: "voiceTimingDesc" },
    { id: "voice-speed", field: "voice_speed", label: "voiceSpeed" },
    { id: "reading-comfort", field: "reading_comfort", label: "readingComfort" },
  ];
  const extensions = new Map();
  let preferences = { voice_speed: 1, reading_comfort: "normal" };
  let speedSupported = true;
  let revision = 0;

  function accept(data, version = revision) {
    if (version !== revision || !data) return;
    for (const [field, labels] of Object.entries(LABELS)) {
      if (Object.hasOwn(labels, data[field])) preferences[field] = data[field];
    }
    if (typeof data.tts_speed_supported === "boolean") speedSupported = data.tts_speed_supported;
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

  function rows(group) {
    return controls.map(({ id, field, label, description }) => {
      if (field === "voice_speed" && !speedSupported) {
        return {
          id, group, label: I18n.t(label), description: I18n.t("voiceSpeedUnavailable"),
          value: I18n.t("voiceNormal"), disabled: true,
        };
      }
      return {
        id, group, label: I18n.t(label),
        ...(description ? { description: I18n.t(description) } : {}),
        value: I18n.t(LABELS[field][selected(field)]),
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

  async function choose(id, api) {
    if (typeof id === "string" && id.startsWith("extension:")) {
      await extensions.get(id.slice("extension:".length))?.onSelect();
      return;
    }
    const control = controls.find((entry) => entry.id === id);
    if (!control) return;
    const { field, label, description } = control;
    if (field === "voice_speed" && !speedSupported) return;
    const current = String(selected(field));
    const choice = await Sheet.open({
      title: I18n.t(label),
      ...(description ? { subtitle: I18n.t(description) } : {}),
      options: Object.entries(LABELS[field]).map(([value, key]) => ({
        id: value, label: I18n.t(key), selected: value === current,
        ...(field === "voice_timing" ? { description: I18n.t(key + "Desc") } : {}),
      })),
      cancelLabel: I18n.t("cancel"),
    });
    if (choice === null || choice === current) return;
    if (field === "voice_speed" && !speedSupported) return;
    const version = ++revision;
    try {
      const value = field === "voice_speed" ? Number(choice) : choice;
      const data = await api("/api/preferences", {
        method: "PATCH", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ [field]: value }),
      });
      accept(data, version);
      if (field === "voice_timing") document.dispatchEvent(new Event("therapy:voice-timing"));
    } catch {
      Toast.show({ message: I18n.t("requestFailed"), duration: 6000, noticeKey: "request-failed" });
    }
  }

  window.TherapyMore = Object.freeze({ registerItem: registerMoreItem });
  window.ConversationSettings = Object.freeze({ accept, load, rows, extensionRows, choose, revision: () => revision });
})();
