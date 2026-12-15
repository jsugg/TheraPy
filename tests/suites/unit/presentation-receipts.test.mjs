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
  const bounds = {top: 10, bottom: 800, left: 30, right: 270, width: 240, height: 790};
  const text = {nodeType: 3, textContent: "A long message. Can you answer the final question?"};
  const textBounds = {top: 770, bottom: 790, left: 30, right: 250, width: 220, height: 20};
  const node = {
    isConnected: true,
    childNodes: [text],
    classList: {contains: (name) => name === "assistant"},
    dataset: {sessionId: "session", turnId: "7", ownerGeneration: "generation"},
    closest: (selector) => selector === "#chat" ? {
      getBoundingClientRect: () => ({top: 20, bottom: 350, left: 20, right: 300}),
    } : null,
    getBoundingClientRect: () => bounds,
    contains: (element) => element === node,
  };
  let clock = 100;
  let intersect;
  let focusActive = false;
  let rootChanged;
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
      documentElement: {classList: {contains: (name) => name === "focus-active" && focusActive}},
      querySelector: (selector) => selector.startsWith("meta") ? {} : null,
      querySelectorAll: () => [node],
      elementFromPoint: () => node,
      createRange: () => ({
        setStart() {},
        setEnd() {},
        getClientRects: () => [textBounds],
      }),
      addEventListener: listen,
    },
    MutationObserver: class {
      constructor(callback) { rootChanged = callback; }
      observe() {}
    },
    IntersectionObserver: class {
      constructor(callback) { intersect = () => callback([{target: node, isIntersecting: true}]); }
      observe() {}
      unobserve() {}
    },
    getComputedStyle: () => ({visibility: "visible"}),
    innerHeight: 400,
    innerWidth: 320,
    Node: {TEXT_NODE: 3},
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
    bounds, textBounds, posts, intersect, receipts: window.PresentationReceipts,
    fire: (type) => listeners.get(type)?.forEach((callback) => callback()),
    setClock: (value) => { clock = value; },
    setFocus: (active) => { focusActive = active; rootChanged(); },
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
  Object.assign(view.textBounds, {top: 300, bottom: 320});
  view.fire("scroll");
  assert.equal(view.posts.length, 1);
  assert.equal(view.posts[0].kind, "text_displayed");
});

test("a one-pixel peek and clipped text do not count as displayed", () => {
  const view = page([true]);
  view.bounds.top = -760;
  view.bounds.bottom = 21;
  Object.assign(view.textBounds, {top: 1, bottom: 21});
  view.intersect();
  assert.equal(view.posts.length, 0);

  view.bounds.top = 360;
  view.bounds.bottom = 410;
  Object.assign(view.textBounds, {top: 370, bottom: 390});
  view.fire("scroll");
  assert.equal(view.posts.length, 0);

  view.bounds.top = 40;
  view.bounds.bottom = 90;
  Object.assign(view.textBounds, {top: 55, bottom: 75, right: 301});
  view.fire("scroll");
  assert.equal(view.posts.length, 0);

  view.textBounds.right = 250;
  view.fire("scroll");
  assert.equal(view.posts.length, 1);
  assert.equal(view.posts[0].kind, "text_displayed");
});

test("failed text and audio receipts retry with their first observed clocks", async () => {
  const view = page([false, "offline", true, true]);
  view.bounds.bottom = 180;
  Object.assign(view.textBounds, {top: 145, bottom: 165});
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


test("a text receipt waits to retry until Focus closes", async () => {
  const view = page([false, true]);
  Object.assign(view.textBounds, {top: 145, bottom: 165});
  view.intersect();
  await new Promise(setImmediate);
  assert.equal(view.posts.length, 1);

  view.setFocus(true);
  await new Promise(setImmediate);
  assert.equal(view.posts.length, 1);
  view.setFocus(false);
  await new Promise(setImmediate);
  assert.equal(view.posts.length, 2);
  assert.equal(view.posts[1].event_mono_ms, view.posts[0].event_mono_ms);
});
