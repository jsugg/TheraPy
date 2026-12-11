import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {test} from "node:test";
import {runInNewContext} from "node:vm";

const script = readFileSync(
  new URL("../../../src/therapy/server/static/ui/presentation-receipts.js", import.meta.url),
  "utf8",
);

function page(statuses) {
  const listeners = new Map();
  const posts = [];
  const bounds = {top: 10, bottom: 800, width: 240, height: 790};
  const node = {
    isConnected: true,
    classList: {contains: (name) => name === "assistant"},
    dataset: {sessionId: "session", turnId: "7", ownerGeneration: "generation"},
    closest: (selector) => selector === "#chat" ? {
      getBoundingClientRect: () => ({top: 20, bottom: 350}),
    } : null,
    getBoundingClientRect: () => bounds,
  };
  let clock = 100;
  let intersect;
  const listen = (type, callback) => {
    const callbacks = listeners.get(type) || [];
    callbacks.push(callback);
    listeners.set(type, callbacks);
  };
  const window = {addEventListener: listen};
  runInNewContext(script, {
    window,
    document: {
      visibilityState: "visible",
      documentElement: {classList: {contains: () => false}},
      querySelector: (selector) => selector.startsWith("meta") ? {} : null,
      querySelectorAll: () => [node],
      addEventListener: listen,
    },
    IntersectionObserver: class {
      constructor(callback) { intersect = () => callback([{target: node, isIntersecting: true}]); }
      observe() {}
      unobserve() {}
    },
    getComputedStyle: () => ({visibility: "visible"}),
    innerHeight: 400,
    performance: {now: () => clock},
    crypto: {randomUUID: () => "epoch"},
    fetch: async (_url, options) => {
      posts.push(JSON.parse(options.body));
      const ok = statuses.shift();
      if (ok === "offline") throw new Error("offline");
      return {ok};
    },
    setTimeout: () => 1,
    clearTimeout() {},
  });
  window.PresentationReceipts.watch(node);
  return {
    bounds, posts, intersect, receipts: window.PresentationReceipts,
    fire: (type) => listeners.get(type)?.forEach((callback) => callback()),
    setClock: (value) => { clock = value; },
  };
}

test("receipts wait until the end of a tall message enters the viewport", () => {
  const view = page([true]);
  view.intersect();
  assert.equal(view.posts.length, 0);
  view.bounds.top = -420;
  view.bounds.bottom = 370;
  view.fire("scroll");
  assert.equal(view.posts.length, 0);
  view.bounds.bottom = 330;
  view.fire("scroll");
  assert.equal(view.posts.length, 1);
  assert.equal(view.posts[0].kind, "text_displayed");
});

test("failed text and audio receipts retry with their first observed clocks", async () => {
  const view = page([false, "offline", true, true]);
  view.bounds.bottom = 180;
  view.intersect();
  view.setClock(150);
  const turn = {sessionId: "session", answerTurnId: 7, ownerGeneration: "generation"};
  view.receipts.liveAudioCompleted(turn);
  await new Promise(setImmediate);
  view.setClock(600);
  view.fire("visibilitychange");
  await new Promise(setImmediate);
  view.fire("visibilitychange");
  view.intersect();
  view.receipts.liveAudioCompleted(turn);
  assert.deepEqual(view.posts.map(({kind, event_mono_ms}) => [kind, event_mono_ms]), [
    ["text_displayed", 100], ["audio_completed", 150],
    ["text_displayed", 100], ["audio_completed", 150],
  ]);
});
