"""Run both shipped offer loops with deterministic replies and time."""

import shutil
import subprocess
from pathlib import Path

import pytest

_STATIC = Path(__file__).resolve().parents[3] / "src/therapy/server/static"


@pytest.mark.parametrize("script", ["app.js", "capture-v62/app.js"])
@pytest.mark.parametrize(
    "scenario",
    [
        "rate", "busy", "terminal", "warming", "full", "budget", "cancel",
        "late-headers", "late-clock", "body-deadline", "body-cancel", "headers-cancel",
    ],
)
def test_offer_retry(script: str, scenario: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    result = subprocess.run(
        [node, "-e", _OFFER, str(_STATIC / script), scenario],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


_OFFER = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const source = fs.readFileSync(process.argv[1], "utf8");
const attempt = {id: 17, controller: new AbortController()};
const scenario = process.argv[2];
const scenarios = {
  rate: [429, null, "2"],
  busy: [503, "busy", "5"],
  terminal: [503, null, "5"],
  warming: [503, "warming", "1"],
  full: [503, "warming", "1"],
  budget: [429, null, "120"],
  cancel: [503, "busy", "5"],
  "late-headers": [429, null, "89"],
  "late-clock": [429, null, "89"],
  "body-deadline": [429, null, "89"],
  "body-cancel": [503, "busy", "5"],
  "headers-cancel": [429, null, "2"],
};
const [status, reason, retryAfter] = scenarios[scenario];
const timers = new Map();
const posts = [];
let now = 0;
let nextTimer = 0;
let refusals = 0;
let finishHeaders;
let startedBody = false;
const answer = {pc_id: "peer"};
const accepted = {ok: true, json: async () => answer};
const settle = () => new Promise(resolve => setImmediate(resolve));

async function advance(target) {
  for (;;) {
    const next = [...timers].sort((a, b) => a[1].at - b[1].at)[0];
    if (!next || next[1].at > target) break;
    const [id, {at, done}] = next;
    timers.delete(id);
    now = at;
    done();
    await settle();
  }
  now = target;
  await settle();
}

const context = vm.createContext({
  performance: {now: () => now},
  Math: Object.assign(Object.create(Math), {random: () => 0.5}),
  AbortController,
  DOMException,
  URLSearchParams,
  Headers,
  window: {},
  OFFER_ANSWER_BUDGET_MS: 12000,
  Reconnect: {refused: () => { refusals += 1; }, progress() {}},
  offerClientId: "page",
  openSessionId: null,
  telemetry: {traceparent: "trace"},
  clearTimeout: id => timers.delete(id),
  setTimeout(done, delay) {
    const id = ++nextTimer;
    timers.set(id, {at: now + delay, done});
    return id;
  },
  fetch(url, {signal, body, headers}) {
    assert.equal(new Headers(headers).get("X-Therapy-Confirmed-Crisis-Country"), "unknown");
    posts.push({url, signal, body, at: now});
    const retry = posts.length > 1;
    if (scenario === "headers-cancel" || (retry && scenario.startsWith("late-"))) {
      // A wrapped fetch can ignore the signal and still return later.
      return new Promise(resolve => { finishHeaders = resolve; });
    }
    if (scenario === "body-cancel" || (retry && scenario === "body-deadline")) {
      return Promise.resolve({
        status: 503,
        json() {
          startedBody = true;
          return new Promise((_, reject) => {
            signal.addEventListener("abort", () => reject(signal.reason), {once: true});
          });
        },
      });
    }
    if (retry) return Promise.resolve(accepted);
    return Promise.resolve({
      status,
      headers: new Headers({"Retry-After": retryAfter}),
      json: async () => ({detail: reason ? {reason, full: scenario === "full"} : "Unavailable"}),
    });
  },
  requireCurrentConnectionAttempt(current) {
    assert.equal(current, attempt);
    if (current.controller.signal.aborted) throw new DOMException("superseded", "AbortError");
  },
  setStatus() {},
  I18n: {t: key => key},
});
const start = source.indexOf("function fetchWithCrisisCountry(");
vm.runInContext(source.slice(start, source.indexOf("async function connect(", start)), context);

(async () => {
  const url = "/api/offer?new_session=1";
  const description = {sdp: "sdp", type: "offer"};
  let result;
  context.postOfferUntilTheServerIsUp(url, description, attempt, () => {}).then(
    value => { result = {value}; },
    error => { result = {error}; },
  );
  await settle();
  assert.equal(posts.length, 1);
  assert.equal(posts[0].url, url + "&client_id=page&seq=17&answer_shown=1");
  assert.equal(posts[0].body, JSON.stringify(description));

  if (scenario === "terminal" || scenario === "budget") {
    assert.match(result?.error?.message ?? "", /Offer failed/);
  } else if (scenario.endsWith("cancel")) {
    if (scenario === "cancel") {
      assert.deepEqual([...timers.values()].map(timer => timer.at), [5125]);
    } else if (scenario === "body-cancel") {
      assert.equal(startedBody, true);
    }
    // Cancel while the timer or request is still pending, without firing a timer.
    attempt.controller.abort();
    await settle();
    assert.equal(timers.size, 0, "cancellation left a timer live");
    assert.equal(result?.error?.name, "AbortError");
    assert.equal(posts.length, 1);
    if (scenario !== "cancel") assert.equal(posts[0].signal.aborted, true);
  } else if (scenario.startsWith("late-") || scenario === "body-deadline") {
    await advance(89125);
    assert.equal(posts.length, 2);
    assert.equal(posts[1].at, 89125);
    assert.equal(posts[1].url, posts[0].url);
    assert.equal(posts[1].body, posts[0].body);
    if (scenario === "late-clock") {
      // A suspended tab can resume with a fetch continuation ahead of its timer.
      now = 98000;
      finishHeaders(accepted);
      await settle();
    } else {
      if (scenario === "body-deadline") assert.equal(startedBody, true);
      await advance(90000);
      if (scenario === "late-headers") {
        await advance(98000);
        finishHeaders(accepted);
        await settle();
      }
    }
    assert.equal(result?.error?.message, "Offer timed out");
    assert.equal(posts[1].signal.aborted, true);
  } else {
    const minimum = ["warming", "full"].includes(scenario) ? 3000 : Number(retryAfter) * 1000;
    assert.deepEqual([...timers.values()].map(timer => timer.at), [minimum + 125]);
    assert.equal(refusals, scenario === "full" ? 0 : 1, "a refused offer is one failed try, a full house none");
    await advance(minimum + 125);
    const value = result?.value;
    assert.equal(value === accepted ? await value.json() : value, answer);
    assert.equal(posts.length, 2);
    assert.equal(posts[1].url, posts[0].url);
    assert.equal(posts[1].body, posts[0].body);
  }
  assert.equal(timers.size, 0);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
