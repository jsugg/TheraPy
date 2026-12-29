const assert = require("node:assert/strict");
const { createHash, webcrypto } = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

const staticDir = path.resolve(__dirname, "../../../src/therapy/server/static");
const html = fs.readFileSync(path.join(staticDir, "index.html"), "utf8");
const uiScripts = [...html.matchAll(/<script src="(\/ui\/[^"]+)"/g)].map((match) => match[1]);
const source = fs.readFileSync(process.env.THERAPY_SW_MUTANT || path.join(staticDir, "sw.js"), "utf8");
const cacheName = source.match(/const CACHE = "([^"]+)"/)[1];
const manifest = cacheName.slice("therapy-shell-".length);
const HEADER = "X-Therapy-Shell-Manifest";
const OLD = "therapy-shell-previous";

function asset(body = "shell", version = manifest, status = 200) {
  return new Response(body, { status, headers: version ? { [HEADER]: version } : {} });
}

function worker(options = {}) {
  const handlers = new Map();
  const version = options.version ?? manifest;
  const current = "therapy-shell-" + version;
  const previous = new Map([["/", asset("previous shell", "previous")]]);
  const stores = options.stores ?? new Map([[OLD, previous]]);
  if (!stores.has(current)) stores.set(current, new Map());
  const active = stores.get(current);
  const windows = options.windows ?? [];
  const messages = [];
  const timers = [];
  const registration = options.registration ?? {};
  let skips = 0;
  let claims = 0;
  let updated = 0;
  let globalMatches = 0;
  let cacheScans = 0;
  const cacheKey = (input) => {
    const url = new URL(typeof input === "string" ? input : input.url, "https://example.test");
    return url.pathname + url.search;
  };
  vm.runInNewContext((options.source ?? source).replace(`const CACHE = "${cacheName}"`, `const CACHE = "${current}"`), {
    URL, URLSearchParams, Headers, AbortSignal: options.AbortSignal ?? AbortSignal, Response, crypto: webcrypto,
    atob, TextEncoder, MessageChannel, clearTimeout,
    setTimeout: (callback) => { timers.push(callback); return timers.length; },
    fetch: options.fetch ?? (async () => asset("shell", version)),
    caches: {
      keys: async () => { cacheScans += 1; options.onCacheScan?.(); return [...stores.keys()]; },
      delete: async (name) => stores.delete(name),
      match: async (input) => {
        globalMatches += 1;
        return previous.get(cacheKey(input))?.clone();
      },
      open: async (name) => {
        if (!stores.has(name)) stores.set(name, new Map());
        const cache = stores.get(name);
        return {
          addAll: async (paths) => paths.forEach((url) => cache.set(url, asset())),
          match: async (input) => cache.get(cacheKey(input))?.clone(),
          put: async (input, response) => cache.set(cacheKey(input), response),
        };
      },
    },
    self: {
      location: { origin: "https://example.test" },
      navigator: { language: options.language },
      registration: Object.assign(registration, { update: async () => { updated += 1; } }),
      addEventListener: (name, handler) => handlers.set(name, handler),
      skipWaiting: async () => { skips += 1; },
      clients: {
        claim: async () => { claims += 1; },
        openWindow: options.openWindow ?? (async () => null),
        matchAll: async () => options.clients ?? windows.map((id) => ({ id, postMessage: (data) => {
          messages.push([id, JSON.parse(JSON.stringify(data))]);
        } })),
      },
    },
  });
  function event(name, args = {}) {
    let promise;
    handlers.get(name)({ ...args, waitUntil: (result) => { promise = result; } });
    return promise;
  }
  function request(pathname, mode = "navigate", headers = new Headers()) {
    let response;
    handlers.get("fetch")({
      request: { url: "https://example.test" + pathname, method: "GET", mode, headers },
      respondWith: (result) => { response = result; },
      waitUntil: options.waitUntil ?? (() => {}),
    });
    return response;
  }
  return {
    active, stores, windows, messages, timers, event, request,
    get skips() { return skips; },
    get claims() { return claims; },
    get updated() { return updated; },
    get globalMatches() { return globalMatches; },
    get cacheScans() { return cacheScans; },
  };
}

for (const legacyVersion of ["v101", "v103"]) {
  test(`an installed ${legacyVersion} client receives the first manifest-v2 activation without SKIP_WAITING`, async () => {
    const old = "therapy-shell-" + legacyVersion;
    const version = "b".repeat(64);
    const probe = worker({ version, stores: new Map([[old, new Map()]]), windows: [1] });
    await probe.event("install");
    assert.equal(probe.skips, 1, "legacy pages cannot ask a waiting worker to activate");
    assert.equal((await probe.active.get("/").text()), "shell");
    await probe.event("activate");
    assert.equal(probe.claims, 0);
    assert.ok(probe.stores.has(old));
    assert.deepEqual(probe.messages.filter(([, data]) => data.type === "sw_activated"),
      [[1, { type: "sw_activated", version: "therapy-shell-" + version }]]);
  });
}

test("a cold service-worker install caches every UI script the page loads", async () => {
  const probe = worker();
  await probe.event("install");
  assert.ok(uiScripts.length > 0, "the page must declare UI scripts");
  assert.deepEqual(uiScripts.filter((url) => !probe.active.has(url)), []);
});

test("a phone can install the whole shell over a 384 kbit/s link without expiring queued assets", async () => {
  let now = 0, pending = 0, peak = 0;
  const probe = worker({
    windows: [1],
    AbortSignal: { timeout: ms => {
      assert.ok(ms > 0 && ms <= 60000, "a stalled install fetch must still time out");
      return { deadline: now + ms };
    } },
    fetch: async (url, { signal }) => {
      peak = Math.max(peak, ++pending);
      // Share one FIFO link. Make elapsed time depend on the shipped files, not CPU speed.
      await new Promise(setImmediate);
      const bytes = fs.readFileSync(path.join(staticDir, url === "/" ? "index.html" : url));
      now += Math.ceil(bytes.length / 48);
      pending--;
      assert.ok(signal.deadline >= now, `${url} expired at ${signal.deadline}ms before delivery at ${now}ms`);
      return asset(bytes);
    },
  });
  await probe.event("install");
  assert.ok(now > 60000, "the fixture must outlast a single install-wide deadline");
  assert.ok(peak > 1 && peak <= 4, `peak simultaneous downloads: ${peak}`);
  assert.ok(probe.active.has("/ui/account-gate.js"));
  assert.deepEqual(uiScripts.filter(url => !probe.active.has(url)), []);
  assert.ok(probe.messages.some(([, data]) => data.event?.outcome === "installed"));
});

test("a refused precache stops scheduling downloads and never activates a partial shell", async () => {
  const calls = [];
  const probe = worker({ windows: [1], fetch: async url => {
    calls.push(url);
    if (url === "/") return asset("denied", manifest, 403);
    await new Promise(setImmediate);
    return asset();
  } });
  await assert.rejects(probe.event("install"), /manifest/i);
  await new Promise(setImmediate);
  assert.ok(calls.length <= 4, `started ${calls.length} downloads on a refused install`);
  assert.equal(probe.active.has("/"), false);
  assert.equal(probe.skips, 0);
  assert.deepEqual(probe.messages.map(([, data]) => data.event.outcome), ["failed"]);
});

test("service worker passes /api audio range requests straight through without intercepting", () => {
  const probe = worker();
  for (const audioPath of [
    "/api/sessions/s1/turns/17/audio",
    "/api/sessions/s1/turns/merged-audio?ids=17,18",
  ]) {
    for (const range of ["bytes=0-1023", "bytes=1024-"]) {
      assert.equal(
        probe.request(audioPath, "no-cors", new Headers({ Range: range })),
        undefined,
        `${audioPath} (${range}) must bypass SW so HTTP 206 byte ranges stay intact`,
      );
    }
  }
});

test("cold install caches account-gate.js when present and skips it on 404", async () => {
  for (const status of [200, 404]) {
    const probe = worker({ fetch: async (url) => asset("gate", manifest,
      url === "/ui/account-gate.js" ? status : 200) });
    await probe.event("install");
    assert.equal(probe.active.has("/ui/account-gate.js"), status === 200);
  }
});

for (const url of ["/", "/ui/account-gate.js"]) {
  test("9a: install rejects a successful headerless response at " + url, async () => {
    const probe = worker({ fetch: async (path) => asset("bytes", path === url ? null : manifest) });
    await assert.rejects(probe.event("install"), /manifest/i);
    assert.equal(probe.skips, 0);
  });
}

test("9a: install rejects changed bytes even with the correct manifest header", async () => {
  const digest = createHash("sha256").update("expected").digest("hex");
  const probe = worker({ source: source.replace("const ASSET_DIGESTS = null;",
    'const ASSET_DIGESTS = {"/": "' + digest + '"};'), fetch: async () => asset("tampered") });
  await assert.rejects(probe.event("install"), /digest/i);
});

test("9b: mismatched network bytes never reach the page or replace its cache", async () => {
  const probe = worker({ fetch: async () => asset("tomorrow", "next-manifest") });
  probe.active.set("/app.js", asset("active bytes"));
  const response = await probe.request("/app.js", "cors");
  assert.equal(await response.text(), "active bytes");
  assert.equal(await probe.active.get("/app.js").text(), "active bytes");
  assert.equal(probe.updated, 1);
});

for (const failure of ["http", "network"]) {
  function failedOrigin() {
    return worker({
      windows: [1],
      fetch: async () => {
        if (failure === "network") throw new Error("offline");
        return asset("origin failure", manifest, 502);
      },
    });
  }

  test("9c: " + failure + " fallback never opens another release's cache", async () => {
    const probe = failedOrigin();
    assert.equal((await probe.request("/")).status, 503);
    assert.equal(probe.globalMatches, 0);
  });

  test("9d: " + failure + " fallback rejects cached bytes with no manifest header", async () => {
    const probe = failedOrigin();
    probe.active.set("/", asset("damaged cache", null));
    assert.equal((await probe.request("/")).status, 503);
    assert.equal(probe.globalMatches, 0);
  });

  test(failure + " navigation fallback returns only its verified active shell", async () => {
    const probe = failedOrigin();
    probe.active.set("/", asset("active shell"));
    assert.equal(await (await probe.request("/")).text(), "active shell");
    assert.equal(probe.globalMatches, 0);
  });

  test(failure + " navigation fallback serves precached sign-in with a return query", async () => {
    const probe = failedOrigin();
    probe.active.set("/signin.html", asset("sign-in shell"));
    const response = await probe.request("/signin.html?return_to=%2F");
    assert.equal(response.status, 200);
    assert.equal(await response.text(), "sign-in shell");
  });
}

test("HTTP subresource failures and navigation 4xx preserve the origin response", async () => {
  for (const [status, mode] of [[503, "cors"], [404, "navigate"]]) {
    const probe = worker({ fetch: async () => asset("origin failure", manifest, status) });
    probe.active.set("/", asset("active shell"));
    assert.equal((await probe.request("/", mode)).status, status);
  }
});

test("health, readiness and version requests go directly to the server", () => {
  const { request } = worker();
  for (const pathname of ["/health", "/ready", "/api/version"]) {
    assert.equal(request(pathname), undefined, pathname);
  }
});

test("manifest-v2 takeover waits for an explicit request and protects other open windows", async () => {
  const previous = "therapy-shell-" + "a".repeat(64);
  const version = "b".repeat(64);
  const current = "therapy-shell-" + version;
  const stores = new Map([[previous, new Map()], ["therapy-shell-v101", new Map()]]);
  const probe = worker({ version, stores, windows: [1, 2] });
  const replies = [];
  const ports = [{ postMessage: (data) => replies.push(JSON.parse(JSON.stringify(data))) }];
  await probe.event("install");
  assert.equal(probe.skips, 0, "install leaves the worker waiting");
  await probe.event("message", { data: { type: "SKIP_WAITING" }, source: { id: 1 }, ports });
  assert.equal(probe.skips, 0, "another window still has an older manifest");
  assert.deepEqual(replies.pop(), { accepted: false, reason: "other_tabs" });
  probe.windows.pop();
  await probe.event("message", { data: { type: "SKIP_WAITING" }, source: { id: 1 }, ports });
  assert.equal(probe.skips, 1);
  assert.deepEqual(replies.pop(), { accepted: true, reason: "ok" });
  await probe.event("activate");
  assert.equal(probe.claims, 0, "activate does not take over an open older page");
  assert.ok(probe.stores.has(previous));
  assert.deepEqual(probe.messages.filter(([, data]) => data.type === "sw_activated"),
    [[1, { type: "sw_activated", version: current }]]);
  await probe.event("message", {
    data: { type: "sw_version", pageVersion: current }, source: { id: 1 }, ports,
  });
  assert.deepEqual(replies, [{ version: current }]);
  assert.deepEqual([...probe.stores.keys()], [current], "old caches survive until the last old window leaves");
});

test("a restarted active worker recovers old cache retirement once per wake", async () => {
  const old = "therapy-shell-" + "a".repeat(64);
  const version = "b".repeat(64);
  const current = "therapy-shell-" + version;
  const windows = [1, 2];
  const stores = new Map([[old, new Map()]]);
  const running = worker({ version, windows, stores });
  await running.event("activate");
  const restarted = worker({ version, windows, stores });
  const hello = (id, pageVersion) => restarted.event("message", {
    data: { type: "sw_version", pageVersion }, source: { id },
  });
  await hello(1);
  assert.equal(restarted.cacheScans, 0, "waiting-worker version queries never retire caches");
  await hello(1, current);
  assert.ok(stores.has(old), "the second window has yet to confirm its version");
  await hello(2, current);
  assert.equal(stores.has(old), false);
  assert.equal(restarted.cacheScans, 1);
});

test("a restarted worker preserves an installing or waiting successor's precache", async () => {
  const next = "therapy-shell-" + "b".repeat(64);
  const version = "a".repeat(64);
  for (const state of ["installing", "waiting"]) {
    const stores = new Map([[next, new Map()]]);
    const registration = { [state]: {} };
    const probe = worker({ version, stores, windows: [1], registration });
    await probe.event("message", {
      data: { type: "sw_version", pageVersion: "therapy-shell-" + version }, source: { id: 1 },
    });
    assert.ok(stores.has(next), state);
  }
});

test("retirement stops if a successor starts installing during cache discovery", async () => {
  const next = "therapy-shell-" + "b".repeat(64);
  const version = "a".repeat(64);
  const stores = new Map();
  const registration = {};
  const probe = worker({ version, stores, windows: [1], registration, onCacheScan: () => {
    registration.installing = {};
    stores.set(next, new Map());
  } });
  await probe.event("message", {
    data: { type: "sw_version", pageVersion: "therapy-shell-" + version }, source: { id: 1 },
  });
  assert.ok(stores.has(next));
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

test("an installed launch paints from its verified styles before the network responds", async () => {
  const version = "d".repeat(64);
  const calls = [];
  const probe = worker({ version, fetch: async (request) => {
    calls.push(request.url);
    return asset("network", version);
  } });
  for (const path of ["/ui/tokens.css", "/styles.css"]) {
    probe.active.set(path, asset("installed", version));
    const response = await probe.request("/_shell/" + version + path, "no-cors");
    assert.equal(await response.text(), "installed");
  }
  assert.deepEqual(calls, []);
  probe.active.set("/styles.css", asset("wrong", "previous"));
  const url = "/_shell/" + version + "/styles.css";
  assert.equal(await (await probe.request(url, "no-cors")).text(), "network");
  assert.equal(await (await probe.request("/styles.css", "no-cors")).text(), "network");
  assert.equal(probe.request("/_shell/" + "e".repeat(64) + "/styles.css", "no-cors"), undefined);
  assert.equal(calls.length, 2);
});

const appManifest = JSON.parse(fs.readFileSync(path.join(staticDir, "manifest.webmanifest"), "utf8"));
const launch = "/?launch=installed";
const homeDigest = createHash("sha256").update(html).digest("hex");
const pinned = source.replace("const ASSET_DIGESTS = null;",
  'const ASSET_DIGESTS = {"/": "' + homeDigest + '"};');

test("the installed start URL preserves the existing app identity", () => {
  assert.equal(appManifest.id, "/");
  assert.equal(appManifest.start_url, launch);
});

test("the installed launch can paint its verified public shell before the first network response", async () => {
  const fetches = [];
  const probe = worker({ source: pinned, fetch: async request => {
    fetches.push(request.url);
    return asset("late network");
  } });
  probe.active.set("/", asset(html));
  assert.equal(createHash("sha256").update(await (await probe.request(launch)).text()).digest("hex"), homeDigest);
  assert.deepEqual(fetches, []);
  assert.equal(probe.request("/api/auth/me", "cors"), undefined);
  assert.equal(probe.request("/api/sessions", "cors"), undefined);
  for (const url of ["/", "/?invite=123", launch + "&return_to=/signin.html", "/signin.html"]) {
    assert.equal(await (await probe.request(url)).text(), "late network");
  }
});

test("a missing, changed or unverified launch document cannot mask a refusal", async () => {
  for (const cached of [null, asset(html, "wrong"), asset(html, null), asset("other"), asset(html, manifest, 403)]) {
    const probe = worker({ source: pinned, fetch: async () => asset("denied", manifest, 403) });
    if (cached) probe.active.set("/", cached);
    assert.equal((await probe.request(launch)).status, 403);
  }
});

test("the next installed launch can paint after recovery from an evicted home document", async () => {
  const pending = [];
  let requests = 0;
  const probe = worker({ source: pinned, waitUntil: work => pending.push(work), fetch: async () => {
    requests++;
    return asset(html);
  } });
  assert.equal((await probe.request(launch)).status, 200);
  await Promise.all(pending);
  assert.equal((await probe.request(launch)).status, 200);
  assert.equal(requests, 1);
});

test("a corrupt home document stays unavailable when offline", async () => {
  const probe = worker({ source: pinned, fetch: async () => { throw new Error("offline"); } });
  probe.active.set("/", asset("other"));
  assert.equal((await probe.request(launch)).status, 503);
});

test("a slow navigation body must stream before the cache write finishes on an older installation", async () => {
  let release;
  const held = new Promise(resolve => { release = resolve; });
  const pending = [];
  const probe = worker({ source: pinned, waitUntil: work => pending.push(work), fetch: async () => asset(html) });
  const open = probe.active.set.bind(probe.active);
  probe.active.set = async (...args) => { await held; return open(...args); };
  try {
    const response = await Promise.race([probe.request("/"), new Promise(resolve => setImmediate(resolve))]);
    assert.equal(response?.status, 200);
    assert.equal(pending.length, 1);
    assert.equal(probe.active.has("/"), false);
  } finally {
    release();
  }
  await Promise.all(pending);
  assert.equal(createHash("sha256").update(await probe.active.get("/").text()).digest("hex"), homeDigest);
});

test("release-pinned startup scripts and fonts need no network after install", async () => {
  const version = "a".repeat(64);
  const paths = ["/ui/account-gate.js", "/ui/fonts/newsreader-latin.woff2",
    "/capture-v62/bootstrap.js", "/static/extension/ui.js", "/app.js", ...uiScripts];
  const digests = Object.fromEntries(paths.map(path => [path, createHash("sha256").update(path).digest("hex")]));
  const requests = [];
  const probe = worker({
    version, source: source.replace("const ASSET_DIGESTS = null;", "const ASSET_DIGESTS = " + JSON.stringify(digests) + ";"),
    fetch: async request => { requests.push(request.url); return asset("network", version); },
  });
  const alias = "/_shell/" + version;
  for (const path of paths) {
    probe.active.set(path, asset(path, version));
    assert.equal(await (await probe.request(alias + path, "no-cors")).text(), path);
  }
  assert.deepEqual(requests, []);
  const gate = "/ui/account-gate.js";
  for (const invalid of [asset("other", "previous"), asset("denied", version, 403), asset("changed", version), null]) {
    probe.active.set(gate, invalid);
    assert.equal(await (await probe.request(alias + gate, "no-cors")).text(), "network");
  }
  assert.equal(await (await probe.request("/?invite=123")).text(), "network");
  assert.equal(requests.length, 5);
  assert.equal(probe.request("/api/auth/me", "cors"), undefined);
});

test("an update downloads only missing, changed or damaged files and preserves the running release", async () => {
  const version = "a".repeat(64);
  const old = "b".repeat(64);
  const paths = ["/", "/app.js", "/styles.css", "/icon.svg", "/avatars/luna/portrait.webp", "/ui/account-gate.js"];
  const digests = Object.fromEntries(paths.map(path => [path, createHash("sha256").update(path).digest("hex")]));
  const previous = new Map(paths.map(path => [path, asset(path, old)]));
  previous.delete("/icon.svg");
  previous.set("/", asset("old document", old));
  previous.set("/app.js", asset("damaged", old));
  const calls = [];
  const probe = worker({
    version, windows: [1], stores: new Map([["therapy-shell-" + old, previous]]),
    source: source.replace(/const SHELL = \[[\s\S]*?\];/, "const SHELL = " + JSON.stringify(paths.slice(0, -1)) + ";")
      .replace(/const OPTIONAL_SHELL = .*;/, 'const OPTIONAL_SHELL = ["/ui/account-gate.js", "/ui/removed.js"];')
      .replace("const ASSET_DIGESTS = null;", "const ASSET_DIGESTS = " + JSON.stringify(digests) + ";"),
    fetch: async path => { calls.push(path); return asset(path, version, path === "/ui/removed.js" ? 404 : 200); },
  });
  await probe.event("install");
  assert.deepEqual(calls.sort(), ["/", "/app.js", "/icon.svg"]);
  for (const path of paths) {
    assert.equal(probe.active.get(path).headers.get(HEADER), version);
    assert.equal(await probe.active.get(path).clone().text(), path);
  }
  assert.equal(previous.get("/styles.css").headers.get(HEADER), old);
  assert.equal(await previous.get("/app.js").text(), "damaged");
  assert.equal(probe.active.has("/ui/removed.js"), false);
  assert.equal(probe.skips, 0);
});

test("a failed update drops its partial cache without touching the installed release", async () => {
  const version = "c".repeat(64);
  const old = "therapy-shell-" + "d".repeat(64);
  const stores = new Map([[old, new Map([["/", asset("installed", old.slice("therapy-shell-".length))]])]]);
  const probe = worker({
    version, stores, windows: [1],
    fetch: async url => {
      if (url === "/styles.css") return asset("full", version, 503);
      await new Promise(setImmediate);
      return asset("fresh", version);
    },
  });
  stores.delete("therapy-shell-" + version);
  await assert.rejects(probe.event("install"), /manifest/i);
  assert.deepEqual([...stores.keys()], [old]);
  assert.equal(await stores.get(old).get("/").text(), "installed");
});

test("navigation and query variants cannot grow the public cache or corrupt a verified entry", async () => {
  const probe = worker({ source: pinned, fetch: async () => asset("variant") });
  probe.active.set("/", asset(html));
  for (const url of ["/?invite=a", "/?invite=b", "/?return_to=somewhere", "/other"]) {
    assert.equal(await (await probe.request(url)).text(), "variant");
  }
  assert.deepEqual([...probe.active.keys()], ["/"]);
  assert.equal(await probe.active.get("/").text(), html);
});

test("old windows retain their own release but not every intermediate release", async () => {
  const old = "therapy-shell-" + "a".repeat(64);
  const middle = "therapy-shell-" + "b".repeat(64);
  const current = "therapy-shell-" + manifest;
  const stores = new Map([[old, new Map()], [middle, new Map()], ["not-therapy", new Map()]]);
  const probe = worker({ stores, windows: [1, 2] });
  const hello = (id, pageVersion) => probe.event("message", {data: {type: "sw_version", pageVersion}, source: {id}});
  await probe.event("activate");
  await hello(1, current);
  assert.ok(stores.has(middle), "unknown window still protected");
  await hello(2, "");
  assert.ok(stores.has(old), "a missing shell version cannot authorize eviction");
  await hello(2, old);
  assert.deepEqual([...stores.keys()], [old, "not-therapy", current]);
  probe.windows.pop();
  await hello(1, current);
  assert.deepEqual([...stores.keys()], ["not-therapy", current]);
});

test("a replacement waiting worker identifies its own cache before the controller prunes", async () => {
  const active = "therapy-shell-" + manifest;
  const superseded = "therapy-shell-" + "a".repeat(64);
  const version = "b".repeat(64);
  const current = "therapy-shell-" + version;
  const stores = new Map([[active, new Map()], [superseded, new Map()], [current, new Map()]]);
  const waiting = {};
  const registration = { waiting };
  const probe = worker({ windows: [1], stores, registration });
  await probe.event("message", { data: { type: "sw_version", pageVersion: active }, source: { id: 1 } });
  const deliver = (source, data) => probe.event("message", { data, source });
  let notice;
  const next = worker({ version, stores, registration: { waiting, active: {postMessage(data) {notice = data;}}} });
  await next.event("message", { data: { type: "sw_version" }, source: {id: 1} });
  assert.equal(notice?.version, current);
  await deliver({id: 1}, notice);
  assert.ok(stores.has(superseded), "a window does not identify the waiting release");
  registration.installing = {};
  await deliver(waiting, notice);
  assert.ok(stores.has(superseded), "a successor may be reusing this release");
  registration.installing = null;
  await deliver(waiting, notice);
  assert.deepEqual([...stores.keys()], [active, current]);
});

const vadCache = "therapy-vendor-vad-v1";
const model = "/vendor/vad/model.onnx";
const vadSource = source.replace("const ASSET_DIGESTS = null;", "const ASSET_DIGESTS = " +
  JSON.stringify({[model]: createHash("sha256").update("voice").digest("hex")}) + ";");

test("retire obsolete voice models and reclaim the optional download only when idle", async () => {
  const retired = "therapy-vendor-vad-v0";
  const stores = new Map([[retired, new Map()], [vadCache, new Map()], ["therapy-shell-" + manifest, new Map()]]);
  const probe = worker({windows: [1, 2], stores, source: vadSource});
  const trim = () => probe.event("message", {data: {type: "trim_public_cache"}, source: {id: 1}});
  await probe.event("activate");
  for (const id of [1, 2]) {
    await probe.event("message", {data: {type: "sw_version", pageVersion: "therapy-shell-" + manifest}, source: {id}});
  }
  assert.equal(stores.has(retired), false);
  await trim();
  assert.ok(stores.has(vadCache), "other window may be recording");
  probe.windows.pop();
  await trim();
  assert.deepEqual([...stores.keys()], ["therapy-shell-" + manifest]);
});

test("a corrupt or unlisted VAD file never enters the voice runtime cache", async () => {
  const cache = new Map([[model, asset("corrupt")]]);
  const probe = worker({stores: new Map([[vadCache, cache]]), source: vadSource, fetch: async () => asset("voice")});
  assert.equal(await (await probe.request(model + "?version=1", "cors")).text(), "voice");
  assert.equal(await cache.get(model).clone().text(), "voice");
  assert.equal(probe.request("/vendor/vad/unused.onnx", "cors"), undefined);
  assert.deepEqual([...cache.keys()], [model]);
  const bad = worker({source: vadSource, fetch: async () => asset("damaged")});
  assert.equal((await bad.request(model, "cors")).status, 503);
  assert.equal(bad.stores.get(vadCache).size, 0);
});

test("VAD remains usable when cache storage is full and pressure during download is harmless", async () => {
  const cache = new Map();
  const stores = new Map([[vadCache, cache]]);
  cache.set = () => { throw new Error("QuotaExceededError"); };
  const probe = worker({stores, windows: [1], source: vadSource, fetch: async () => {
    await probe.event("message", {data: {type: "trim_public_cache"}, source: {id: 1}});
    return asset("voice");
  }});
  assert.equal(await (await probe.request(model, "cors")).text(), "voice");
  assert.ok(stores.has(vadCache));
  assert.equal(cache.size, 0);
});

test("notifications speak the app language and never reveal the check-in topic", async () => {
  const pushes = {
    check_in: { type: "reflection_available", channel: "check_in", url: "/#check-ins", job_id: "j1", topic: "private" },
    reflection: { type: "reflection_available", url: "/#model", job_id: "j2" },
    answer: { type: "answer_available", url: "/#session/s1", session_id: "s1" },
  };
  const words = {
    en: ["Just checking in to see how you are.", "A reflection is available whenever you want it.", "Your answer is ready."],
    es: ["Paso a ver cómo estás.", "Tienes una reflexión para ver cuando quieras.", "Tu respuesta está lista."],
    pt: ["Passando para saber como você está.", "Há uma reflexão para você ver quando quiser.", "Sua resposta está pronta."],
  };
  // The device language, unless the person chose another one in the app.
  for (const [language, chosen, expected] of [
    ["en-US", null, "en"], ["es-419", null, "es"], ["pt-BR", null, "pt"],
    ["fr-FR", null, "en"], [undefined, null, "en"], ["en-US", "pt", "pt"],
  ]) {
    const shown = [];
    const stores = new Map();
    if (chosen) stores.set("therapy-app-language", new Map([["/app-language", new Response(chosen)]]));
    const probe = worker({ language, stores, registration: {
      showNotification: async (title, options) => { shown.push({ title, ...options }); },
    } });
    for (const payload of Object.values(pushes)) {
      await probe.event("push", { data: { json: () => ({ title: "TheraPy", ...payload }) } });
    }
    assert.deepEqual(shown.map(({ body }) => body), words[expected]);
    assert.doesNotMatch(JSON.stringify(shown), /private/);
    assert.equal(new Set(shown.map(({ tag }) => tag)).size, 3, "one notification replaced another kind");
    assert.deepEqual(shown.map(({ renotify }) => renotify), [true, false, true]);
    assert.equal(shown[0].data.url, "/#check-ins");
  }
});

const validVapIdBytes = Uint8Array.from([4, ...Array.from({ length: 64 }, (_, i) => (i + 1) & 0xff)]);
const validVapidPublicKey = Buffer.from(validVapIdBytes).toString("base64url");

function fakePushSubscription(endpoint, p256dh = "p256dh-val", auth = "auth-val") {
  return {
    endpoint,
    toJSON: () => ({ endpoint, keys: { p256dh, auth } }),
  };
}

test("pushsubscriptionchange with newSubscription registers it, retires the old endpoint, and reports refreshed", async () => {
  const oldEndpoint = "https://push.example.test/old-sub";
  const newEndpoint = "https://push.example.test/new-sub";
  const oldId = createHash("sha256").update(oldEndpoint).digest("hex");
  const requests = [];
  const probe = worker({
    windows: [1],
    fetch: async (url, init = {}) => {
      requests.push({
        url: String(url),
        method: init.method || "GET",
        credentials: init.credentials,
        body: init.body ? JSON.parse(init.body) : null,
      });
      if (url === "/api/push/subscriptions" && init.method === "POST") {
        return new Response(JSON.stringify({ subscription_id: "new-id" }), { status: 200 });
      }
      if (url === `/api/push/subscriptions/${oldId}` && init.method === "DELETE") {
        return new Response(null, { status: 404 });
      }
      throw new Error(`unexpected fetch ${init.method || "GET"} ${url}`);
    },
  });

  await probe.event("pushsubscriptionchange", {
    oldSubscription: fakePushSubscription(oldEndpoint),
    newSubscription: fakePushSubscription(newEndpoint, "k-new", "a-new"),
  });

  assert.deepEqual(requests, [
    {
      url: "/api/push/subscriptions",
      method: "POST",
      credentials: "same-origin",
      body: { endpoint: newEndpoint, p256dh: "k-new", auth: "a-new" },
    },
    {
      url: `/api/push/subscriptions/${oldId}`,
      method: "DELETE",
      credentials: "same-origin",
      body: null,
    },
  ]);
  assert.deepEqual(
    probe.messages.map(([, data]) => data.event),
    [{ name: "push_lifecycle", outcome: "refreshed" }],
  );
});

test("pushsubscriptionchange with unchanged endpoint does not delete the newly registered subscription", async () => {
  const endpoint = "https://push.example.test/same-endpoint";
  const requests = [];
  const probe = worker({
    windows: [1],
    fetch: async (url, init = {}) => {
      requests.push({ url: String(url), method: init.method || "GET" });
      if (url === "/api/push/subscriptions" && init.method === "POST") {
        return new Response(JSON.stringify({ subscription_id: "same-id" }), { status: 200 });
      }
      throw new Error(`unexpected fetch ${init.method || "GET"} ${url}`);
    },
  });

  await probe.event("pushsubscriptionchange", {
    oldSubscription: fakePushSubscription(endpoint, "k-old", "a-old"),
    newSubscription: fakePushSubscription(endpoint, "k-rotated", "a-rotated"),
  });

  assert.deepEqual(requests, [{ url: "/api/push/subscriptions", method: "POST" }]);
  assert.deepEqual(
    probe.messages.map(([, data]) => data.event),
    [{ name: "push_lifecycle", outcome: "refreshed" }],
  );
});

test("pushsubscriptionchange without newSubscription fetches public key, resubscribes, registers, and retires old", async () => {
  const oldEndpoint = "https://push.example.test/expired-sub";
  const freshEndpoint = "https://push.example.test/fresh-sub";
  const oldId = createHash("sha256").update(oldEndpoint).digest("hex");
  const requests = [];
  const subscribeCalls = [];
  const probe = worker({
    windows: [1],
    registration: {
      pushManager: {
        subscribe: async (options) => {
          subscribeCalls.push(options);
          return fakePushSubscription(freshEndpoint, "k-fresh", "a-fresh");
        },
      },
    },
    fetch: async (url, init = {}) => {
      requests.push({
        url: String(url),
        method: init.method || "GET",
        cache: init.cache,
        credentials: init.credentials,
        body: init.body ? JSON.parse(init.body) : null,
      });
      if (url === "/api/push/public-key") {
        return new Response(JSON.stringify({ public_key: validVapidPublicKey }), { status: 200 });
      }
      if (url === "/api/push/subscriptions" && init.method === "POST") {
        return new Response(JSON.stringify({ subscription_id: "fresh-id" }), { status: 200 });
      }
      if (url === `/api/push/subscriptions/${oldId}` && init.method === "DELETE") {
        return new Response(JSON.stringify({ deleted: oldId }), { status: 200 });
      }
      throw new Error(`unexpected fetch ${init.method || "GET"} ${url}`);
    },
  });

  await probe.event("pushsubscriptionchange", {
    oldSubscription: fakePushSubscription(oldEndpoint),
  });

  assert.equal(subscribeCalls.length, 1);
  assert.equal(subscribeCalls[0].userVisibleOnly, true);
  assert.deepEqual(Array.from(subscribeCalls[0].applicationServerKey), Array.from(validVapIdBytes));
  assert.deepEqual(requests, [
    {
      url: "/api/push/public-key",
      method: "GET",
      cache: "no-store",
      credentials: "same-origin",
      body: null,
    },
    {
      url: "/api/push/subscriptions",
      method: "POST",
      cache: undefined,
      credentials: "same-origin",
      body: { endpoint: freshEndpoint, p256dh: "k-fresh", auth: "a-fresh" },
    },
    {
      url: `/api/push/subscriptions/${oldId}`,
      method: "DELETE",
      cache: undefined,
      credentials: "same-origin",
      body: null,
    },
  ]);
  assert.deepEqual(
    probe.messages.map(([, data]) => data.event),
    [{ name: "push_lifecycle", outcome: "refreshed" }],
  );
});

for (const scenario of ["subscribe_rejected", "invalid_public_key", "server_locked_423", "server_unauthorized_401"]) {
  test(`pushsubscriptionchange reports deactivated and cleans up old endpoint on ${scenario}`, async () => {
    const oldEndpoint = `https://push.example.test/old-${scenario}`;
    const oldId = createHash("sha256").update(oldEndpoint).digest("hex");
    const deletes = [];
    const probe = worker({
      windows: [1],
      registration: {
        pushManager: {
          subscribe: async () => {
            if (scenario === "subscribe_rejected") throw new Error("permission revoked");
            return fakePushSubscription("https://push.example.test/recreated", "k", "a");
          },
        },
      },
      fetch: async (url, init = {}) => {
        if (url === "/api/push/public-key") {
          const badKey = Buffer.from(Uint8Array.from([3, ...Array(64).fill(1)])).toString("base64url");
          return new Response(
            JSON.stringify({ public_key: scenario === "invalid_public_key" ? badKey : validVapidPublicKey }),
            { status: 200 },
          );
        }
        if (url === "/api/push/subscriptions" && init.method === "POST") {
          const status = scenario === "server_locked_423" ? 423 : 401;
          return new Response(JSON.stringify({ detail: "refused" }), { status });
        }
        if (url === `/api/push/subscriptions/${oldId}` && init.method === "DELETE") {
          deletes.push(String(url));
          return new Response(null, { status: 404 });
        }
        throw new Error(`unexpected fetch ${init.method || "GET"} ${url}`);
      },
    });

    await probe.event("pushsubscriptionchange", {
      oldSubscription: fakePushSubscription(oldEndpoint),
    });

    assert.deepEqual(deletes, [`/api/push/subscriptions/${oldId}`]);
    assert.deepEqual(
      probe.messages.map(([, data]) => data.event),
      [{ name: "push_lifecycle", outcome: "deactivated" }],
    );
  });
}

test("push_test payload shows localized test notification and notifies open windows", async () => {
  const expectedByLocale = {
    en: "Notifications are working on this device.",
    es: "Las notificaciones funcionan en este dispositivo.",
    pt: "As notificações estão funcionando neste dispositivo.",
  };
  for (const [language, expectedBody] of Object.entries(expectedByLocale)) {
    const shown = [];
    const probe = worker({
      language,
      windows: [1],
      registration: {
        showNotification: async (title, options) => { shown.push({ title, ...options }); },
      },
    });
    await probe.event("push", {
      data: {
        json: () => ({
          title: "TheraPy",
          type: "reflection_available",
          channel: "push_test",
          url: "/#check-ins",
        }),
      },
    });
    assert.equal(shown.length, 1);
    assert.equal(shown[0].body, expectedBody);
    assert.equal(shown[0].tag, "therapy-push-test");
    assert.equal(shown[0].renotify, true);
    assert.equal(shown[0].data.push_test, true);
    assert.equal(shown[0].data.url, "/#check-ins");
    assert.ok(
      probe.messages.some(([, data]) => data.type === "push_test_received"),
      `expected push_test_received window message for ${language}`,
    );
  }
});

test("notificationclick on push_test confirms in open window without navigating away", async () => {
  const received = [];
  let focused = 0;
  let navigated = 0;
  let closed = 0;
  const openClient = {
    id: 1,
    url: "https://example.test/?launch=installed",
    focus: async () => { focused += 1; return openClient; },
    navigate: async () => { navigated += 1; return openClient; },
    postMessage: (data, ports = []) => {
      received.push(data);
      if (data?.type === "push_test_confirmed" && ports[0]) ports[0].postMessage(true);
    },
  };
  const probe = worker({ clients: [openClient] });
  await probe.event("notificationclick", {
    notification: {
      close: () => { closed += 1; },
      data: { url: "/#check-ins", push_test: true },
    },
  });
  assert.equal(closed, 1);
  assert.equal(focused, 1);
  assert.equal(navigated, 0);
  assert.ok(received.some((msg) => msg.type === "push_test_confirmed"));
});

test("a cold check-in opens before either reporting request finishes", async () => {
  const routes = [], requests = [], timeouts = [];
  let release;
  const stalled = new Promise(resolve => { release = resolve; });
  const probe = worker({
    openWindow: async url => routes.push(url),
    AbortSignal: { timeout(ms) { timeouts.push(ms); return AbortSignal.timeout(ms); } },
    fetch: (url, options) => {
      requests.push([url, options.signal]);
      return stalled;
    },
  });
  const clicked = probe.event("notificationclick", {
    notification: { close() {}, data: { url: "/#check-ins", job_id: "a+b" } },
  });
  await new Promise(setImmediate);
  try {
    assert.deepEqual(routes, ["https://example.test/#check-ins?job=a%2Bb"]);
    assert.deepEqual(requests.map(([url]) => url).sort(),
      ["/api/proactivity/jobs/a%2Bb/opened", "/api/telemetry/client"]);
    assert.ok(requests.every(([, signal]) => signal instanceof AbortSignal));
    assert.ok(timeouts.length >= 2 && timeouts.every(ms => ms > 0 && ms <= 8000));
  } finally {
    release(asset());
    await clicked;
  }
});

for (const hash of ["#check-ins", "#model"]) {
  test(`a warm ${hash} tap keeps a live installed window and sends the job separately`, async () => {
    const events = [];
    const client = {
      url: "https://example.test/?launch=installed",
      focus() { events.push("focus"); },
      navigate(url) { events.push(url); return Promise.resolve(client); },
      postMessage(data, ports) {
        if (data.type !== "open_hash") return;
        events.push([data.hash, data.jobId]);
        ports[0].postMessage(hash === "#model" ? hash : true);
      },
    };
    const probe = worker({ clients: [client] });
    await probe.event("notificationclick", {
      notification: { close() {}, data: { url: "/" + hash, job_id: "j1" } },
    });
    assert.deepEqual(events, [[hash, "j1"], "focus"]);
  });
}

test("only an unacknowledged check-in navigates, carrying the job in the fragment", async () => {
  const events = [];
  const client = {
    url: "https://example.test/",
    focus() { events.push("focus"); },
    navigate(url) { events.push(url); return Promise.resolve(client); },
    postMessage(data) { if (data.type === "open_hash") events.push(data.hash); },
  };
  const probe = worker({ clients: [client] });
  const clicked = probe.event("notificationclick", {
    notification: { close() {}, data: { url: "/#check-ins", job_id: "j1" } },
  });
  await new Promise(setImmediate);
  assert.deepEqual(events, ["#check-ins"]);
  probe.timers.at(-1)();
  await clicked;
  assert.deepEqual(events, ["#check-ins", "https://example.test/#check-ins?job=j1", "focus"]);
});

test("a cold test notification carries its confirmation through unlock", async () => {
  const urls = [];
  const probe = worker({ openWindow: async url => urls.push(url) });
  await probe.event("notificationclick", {
    notification: { close() {}, data: { url: "/#check-ins", push_test: true } },
  });
  assert.deepEqual(urls, ["https://example.test/#check-ins?test=confirmed"]);
});

test("a cold digest retains its model destination", async () => {
  const urls = [];
  const probe = worker({ openWindow: async url => urls.push(url) });
  await probe.event("notificationclick", {
    notification: { close() {}, data: { url: "/#model", job_id: "digest" } },
  });
  assert.deepEqual(urls, ["https://example.test/#model"]);
});

test("a sign-in document does not take a tap away from an open app window", async () => {
  const events = [];
  const client = {
    url: "https://example.test/",
    focus() { events.push("focus"); },
    navigate(url) { events.push(url); return Promise.resolve(client); },
    postMessage(data, ports) {
      if (data.type !== "open_hash") return;
      events.push(data.hash);
      ports[0].postMessage(data.hash);
    },
  };
  const probe = worker({ clients: [{ ...client, url: "https://example.test/signin.html" }, client] });
  await probe.event("notificationclick", {
    notification: { close() {}, data: { url: "/#model" } },
  });
  assert.deepEqual(events, ["#model", "focus"]);
});

test("legacy generic ack cannot swallow a warm Memories tap", async () => {
  const events = [];
  const client = {
    url: "https://example.test/?launch=installed",
    focus() { events.push("focus"); },
    navigate(url) { events.push(url); return Promise.resolve(client); },
    postMessage(data, ports) {
      if (data.type === "open_hash") ports[0].postMessage(true);
    },
  };
  await worker({ clients: [client] }).event("notificationclick", {
    notification: { close() {}, data: { url: "/#model", job_id: "digest" } },
  });
  assert.deepEqual(events, ["https://example.test/#model", "focus"]);
});

test("a legacy home tab needs a new document for the startup-only Memories route", async () => {
  const events = [];
  const client = {
    url: "https://example.test/",
    postMessage(data, ports) {
      if (data.type !== "open_hash") return;
      client.url += data.hash;
      ports[0].postMessage(true);
    },
    focus() { events.push("focus"); },
    async navigate(url) { events.push(["navigate", url]); return client; },
  };
  await worker({clients: [client], openWindow: async url => events.push(["open", url])}).event("notificationclick", {
    notification: { close() {}, data: { url: "/#model", job_id: "digest" } },
  });
  assert.deepEqual(events, [["open", "https://example.test/#model"]]);
});
