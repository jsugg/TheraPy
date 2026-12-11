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

test("cold install caches account-gate.js when served (200) and skips it on 404 (accounts off)", async () => {
  for (const status of [200, 404]) {
    const handlers = new Map();
    const put = [];
    const context = vm.createContext({
      fetch: async (url) => new Response("gate", { status, headers: { "X-Url": url } }),
      caches: {
        open: async () => ({
          addAll: async () => {},
          put: async (url) => put.push(url),
        }),
      },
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
    assert.deepEqual(put, status === 200 ? ["/ui/account-gate.js"] : []);
  }
});

function worker(status, shell) {
  const handlers = new Map();
  const cached = [];
  const messages = [];
  const timers = [];
  let claimed = false;
  const optionsSeen = [];
  vm.runInNewContext(fs.readFileSync(path.join(staticDir, "sw.js"), "utf8"), {
    URL, AbortSignal,
    setTimeout: (callback) => timers.push(callback),
    fetch: async () => new Response("deploy response", { status }),
    caches: {
      keys: async () => [],
      match: async (key) => {
        assert.equal(key, "/");
        return shell;
      },
      open: async () => ({ put: async (...args) => cached.push(args) }),
    },
    self: {
      addEventListener: (name, handler) => handlers.set(name, handler),
      clients: {
        claim: async () => { claimed = true; },
        matchAll: async (options) => {
          optionsSeen.push(options);
          return [1, 2].map((id) => ({ postMessage: (data) => {
            if (data.type === "sw_activated") assert.equal(claimed, true);
            messages.push([id, JSON.parse(JSON.stringify(data))]);
          } }));
        },
      },
    },
  });
  function request(pathname, mode = "navigate") {
    let response;
    handlers.get("fetch")({
      request: { url: "https://example.test" + pathname, method: "GET", mode },
      respondWith: (result) => { response = result; },
    });
    return response;
  }
  return { handlers, request, cached, messages, optionsSeen, timers };
}

for (const status of [502, 503]) {
  test(`a navigation served HTTP ${status} opens the cached shell`, async () => {
    const shell = new Response("cached shell");
    const { request, cached, messages, timers } = worker(status, shell);
    const response = await request("/conversation?from=push");
    assert.equal(response.status, 200);
    assert.equal(await response.text(), "cached shell");
    assert.deepEqual(cached, []);
    assert.equal(timers.length, 1);
    timers[0]();
    await new Promise((resolve) => setImmediate(resolve));
    assert.deepEqual(messages[0]?.[1], {
      type: "telemetry",
      event: { name: "shell_fetch", outcome: "error", dropped_events: 1 },
    });
  });
}
test("5xx subresources, shell cache misses and navigation 4xx return the origin response", async () => {
  for (const [status, mode, shell] of [
    [503, "cors", new Response("cached shell")],
    [502, "navigate", undefined],
    [404, "navigate", new Response("cached shell")],
  ]) {
    const { request, cached } = worker(status, shell);
    assert.equal((await request("/", mode)).status, status);
    assert.deepEqual(cached, []);
  }
});
test("health, readiness and version requests go directly to the server", () => {
  const { request } = worker(200);
  for (const pathname of ["/health", "/ready", "/api/version"]) {
    assert.equal(request(pathname), undefined, pathname);
  }
});
test("activation announces CACHE to every window and the controller answers version queries", async () => {
  const source = fs.readFileSync(path.join(staticDir, "sw.js"), "utf8");
  const version = source.match(/const CACHE = "([^"]+)"/)[1];
  const { handlers, messages, optionsSeen } = worker(200);
  let activated;
  handlers.get("activate")({ waitUntil: (promise) => { activated = promise; } });
  await activated;
  assert.deepEqual(messages.filter(([, data]) => data.type === "sw_activated"),
    [1, 2].map((id) => [id, { type: "sw_activated", version }]));
  assert.ok(optionsSeen.every(({ type, includeUncontrolled }) => type === "window" && includeUncontrolled));
  const replies = [];
  handlers.get("message")({ data: { type: "sw_version" } });
  handlers.get("message")({
    data: { type: "sw_version" },
    ports: [{ postMessage: (data) => replies.push(JSON.parse(JSON.stringify(data))) }],
  });
  assert.deepEqual(replies, [{ version }]);
});

test("the voice outbox stays pending from an upload through retry backoff", async () => {
  const { VoiceOutbox } = await import(path.join(staticDir, "capture-v62/voice-outbox.js"));
  const tick = () => new Promise((resolve) => setImmediate(resolve));
  const publication = { id: "turn", session: "session", settle: async () => {} };
  let answer;
  const outbox = new VoiceOutbox({
    store: { items: () => [], subscribe: () => () => {} },
    publications: async () => [publication],
    post: () => new Promise((resolve) => { answer = resolve; }),
  });
  try {
    await tick();
    assert.equal(outbox.hasPending(), true, "upload");
    answer("retry");
    await tick();
    assert.equal(outbox.hasPending(), true, "backoff");
    outbox.retryNow();
    await tick();
    answer("accepted");
    await tick();
    assert.equal(outbox.hasPending(), false, "accepted");
  } finally {
    outbox.close();
  }
});
