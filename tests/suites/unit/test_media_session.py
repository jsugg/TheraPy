"""Exercise the browser Media Session adapter with Node's real module loader."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.unit
def test_media_session_sync_dispatch_and_teardown() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    module = (
        Path(__file__).resolve().parents[3]
        / "src/therapy/server/static/ui/media-session.js"
    )
    subprocess.run(
        [node, "-e", _NODE_TESTS, str(module)],
        text=True,
        check=True,
    )


_NODE_TESTS = r"""
 (async () => {
const assert = require("node:assert/strict");
const fs = require("node:fs");

class Metadata {
  constructor(fields) { Object.assign(this, fields); }
}
Object.defineProperty(globalThis, "MediaMetadata", {configurable: true, value: Metadata});

const source = fs.readFileSync(process.argv[1], "utf8");
const moduleUrl = "data:text/javascript;base64," + Buffer.from(source).toString("base64");
const {createMediaSession} = await import(moduleUrl);

const actions = new Map();
const mediaSession = {
  metadata: null,
  setActionHandler(action, handler) {
    if (handler === null) actions.delete(action);
    else actions.set(action, handler);
  },
};
const calls = [];
const session = createMediaSession({mediaSession});
session.sync(
  {title: "First reply", artist: "TheraPy", album: "Conversation", artwork: []},
  {
    play: () => calls.push("play-first"),
    pause: () => calls.push("pause-first"),
    stop: () => calls.push("stop-first"),
  },
);
assert.deepEqual({...mediaSession.metadata}, {
  title: "First reply", artist: "TheraPy", album: "Conversation", artwork: [],
});
for (const action of ["play", "pause", "stop"]) actions.get(action)();
assert.deepEqual(calls, ["play-first", "pause-first", "stop-first"]);

session.sync({title: "Second reply"}, {play: () => calls.push("play-second")});
assert.equal(mediaSession.metadata.title, "Second reply");
assert.equal(mediaSession.metadata.artist, undefined);
assert.equal(actions.has("pause"), false);
assert.equal(actions.has("stop"), false);
actions.get("play")();
assert.deepEqual(calls.at(-1), "play-second");

const replacement = createMediaSession({mediaSession});
replacement.sync({title: "Current reply"}, {play: () => calls.push("current-play")});
session.clear();
assert.equal(mediaSession.metadata.title, "Current reply");
actions.get("play")();
assert.deepEqual(calls.at(-1), "current-play");

const resilientActions = new Map();
const partiallySupported = {
  metadata: null,
  setActionHandler(action, handler) {
    if (action === "pause") throw new Error("unsupported action");
    if (handler === null) resilientActions.delete(action);
    else resilientActions.set(action, handler);
  },
};
const resilient = createMediaSession({mediaSession: partiallySupported});
assert.doesNotThrow(() => resilient.sync({title: "Supported"}, {
  play: () => calls.push("resilient-play"),
  pause: () => calls.push("resilient-pause"),
  stop: () => calls.push("resilient-stop"),
}));
resilientActions.get("play")();
resilientActions.get("stop")();
assert.deepEqual(calls.slice(-2), ["resilient-play", "resilient-stop"]);

const originalNavigator = Object.getOwnPropertyDescriptor(globalThis, "navigator");
Object.defineProperty(globalThis, "navigator", {configurable: true, value: undefined});
assert.doesNotThrow(() => {
  const unavailable = createMediaSession();
  unavailable.sync({title: "No API"}, {play() { throw new Error("must not run"); }});
  unavailable.clear();
});
if (originalNavigator) Object.defineProperty(globalThis, "navigator", originalNavigator);
else delete globalThis.navigator;

replacement.clear();
assert.equal(mediaSession.metadata, null);
assert.deepEqual([...actions.keys()], []);
session.clear();
assert.equal(mediaSession.metadata, null);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
