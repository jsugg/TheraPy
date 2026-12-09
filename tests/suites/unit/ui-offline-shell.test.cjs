const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

const staticDir = path.resolve(__dirname, "../../../src/therapy/server/static");
const html = fs.readFileSync(path.join(staticDir, "index.html"), "utf8");
const uiScripts = [...html.matchAll(/<script src="(\/ui\/[^\"]+)"/g)].map((match) => match[1]);

test("a cold service-worker install caches every UI script the page loads", async () => {
  const handlers = new Map();
  const cached = new Set();
  const context = vm.createContext({
    caches: { open: async () => ({ addAll: async (urls) => urls.forEach((url) => cached.add(url)) }) },
    self: {
      addEventListener: (name, handler) => handlers.set(name, handler),
      skipWaiting: async () => {},
      clients: { matchAll: async () => [{ postMessage() {} }] },
    },
  });
  vm.runInContext(fs.readFileSync(path.join(staticDir, "sw.js"), "utf8"), context);
  let installed;
  handlers.get("install")({ waitUntil: (promise) => { installed = promise; } });
  await installed;
  assert.ok(uiScripts.length > 0, "the page must declare UI scripts");
  const missing = uiScripts.filter((url) => !cached.has(url));
  assert.deepEqual(missing, [], "UI modules missing from the cold offline shell");
});
