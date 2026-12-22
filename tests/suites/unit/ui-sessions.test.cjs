const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

const staticDir = path.resolve(__dirname, "../../../src/therapy/server/static");

class Element {
  constructor() {
    this.children = [];
    this.dataset = {};
    this.value = "";
    this.className = "";
    this.classList = { add() {}, remove() {}, toggle() {} };
  }
  append(...children) { this.children.push(...children); }
  appendChild(child) { this.append(child); return child; }
  replaceChildren(...children) { this.children = children; }
  setAttribute() {}
  removeAttribute() {}
  addEventListener() {}
  focus() {}
  querySelector() { return null; }
  querySelectorAll() { return []; }
  set textContent(value) { this.children = [String(value)]; }
  get textContent() {
    return this.children.map((child) => typeof child === "string" ? child : child.textContent).join("");
  }
}

async function rowMetadata(locale, session) {
  const ids = new Map();
  const document = {
    readyState: "loading",
    documentElement: new Element(),
    addEventListener() {},
    createElement: () => new Element(),
    createElementNS: () => new Element(),
    getElementById(id) {
      if (!ids.has(id)) ids.set(id, new Element());
      return ids.get(id);
    },
  };
  const context = vm.createContext({
    document,
    navigator: { language: locale },
    console,
    localStorage: { getItem: () => null, setItem() {} },
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    requestAnimationFrame: (fn) => fn(),
    fetch: async () => ({ ok: true, json: async () => ({ sessions: [session] }) }),
  });
  context.window = context;
  for (const name of ["ui/i18n.js", "ui/dates.js", "ui/sessions.js"]) {
    vm.runInContext(fs.readFileSync(path.join(staticDir, name), "utf8"), context);
  }
  await context.Sessions.open();
  const nodes = ids.get("session-list").children.flatMap((groupOrRow) =>
    groupOrRow.children.filter((child) => child.className?.startsWith("session-card")),
  );
  assert.equal(nodes.length, 1, "the session card must render");
  return nodes[0].children.find((child) => child.className === "session-meta").textContent;
}

const session = {
  id: "intake-only", title: "Conversation", started_at: "2026-11-01T12:00:00Z",
  ended_at: "2026-11-01T12:01:00Z", turn_count: 0,
};

for (const [locale, singular, plural] of [
  ["en", "1 voice message", "2 voice messages"],
  ["es", "1 mensaje de voz", "2 mensajes de voz"],
  ["pt", "1 mensagem de voz", "2 mensagens de voz"],
]) {
  test(`${locale}: one intake is a voice message`, async () => {
    const text = await rowMetadata(locale, { ...session, voice_intake_count: 1 });
    assert.ok(text.endsWith(` · ${singular}`), text);
  });
  test(`${locale}: multiple intakes are counted`, async () => {
    const text = await rowMetadata(locale, { ...session, voice_intake_count: "2" });
    assert.ok(text.endsWith(` · ${plural}`), text);
  });
}

for (const [label, overrides, expected] of [
  ["older response without intake counts", {}, "0 messages"],
  ["empty session", { voice_intake_count: 0 }, "0 messages"],
  ["settled transcript", { turn_count: 3, voice_intake_count: 2 }, "3 messages"],
]) {
  test(label, async () => {
    const text = await rowMetadata("en", { ...session, ...overrides });
    assert.ok(text.endsWith(` · ${expected}`), text);
  });
}
