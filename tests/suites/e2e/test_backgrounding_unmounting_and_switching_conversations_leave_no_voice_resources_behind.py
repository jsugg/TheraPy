"""Every way of leaving a live conversation releases its voice resources.

The probes wrap native browser objects but preserve and call their real
implementations. Each test uses the shipped app, browser media stack, WebRTC
peer, data channel, and real voice server.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Never, SupportsInt, cast

import pytest
from playwright.sync_api import Browser, Page, Worker
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.test_a_transcribed_utterance_is_never_answered_with_a_failure_reply import (
    _REAL_AUDIO_AND_WIRE_PROBE,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import (
    V62_CAPTURE_PROBE,
    assert_v62_capture_probe_clean,
    trusted_mic_press,
)
from tests.utils.mic_keep_alive import MIC_KEEP_ALIVE_JS
from tests.utils.page_visibility import hide_page, show_page
from tests.utils.page_waits import wait_for_async_predicate
from tests.utils.type_contracts import PointerDispatcher

pytestmark = pytest.mark.e2e

_CONNECT_CEILING_MS = 60_000

_FIREFOX_GRAPH_STARTED = re.compile(r"/MediaTrackGraph Starting up MediaTrackGraph ([0-9a-f]+) for window")
_FIREFOX_GRAPH_ACTIVE = re.compile(r"/MediaTrackGraph ([0-9a-f]+): +Adding media track [0-9a-f]+, count [1-9]")
_FIREFOX_GRAPH_IDLE = re.compile(r"/MediaTrackGraph ([0-9a-f]+): (?:Removed media track [0-9a-f]+, count 0|Shutting down graph)$")
_FIREFOX_CHANNEL_STATE = re.compile(r"/DataChannel ([0-9a-f]+): RTCDataChannel .+ changing ready state \w+ -> (\w+)$")


@pytest.fixture(scope="session")
def firefox_lifecycle_logs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("firefox-lifecycle")


@pytest.fixture(scope="module")
def browser(
    request: pytest.FixtureRequest,
    browser_name: str,
    launch_browser: Callable[..., Browser],
    browser_type_launch_args: Mapping[str, object],
    firefox_lifecycle_logs: Path,
) -> Iterator[Browser]:
    if browser_name != "firefox":
        yield cast("Browser", request.getfixturevalue("browser"))
        return

    env = cast("Mapping[str, str]", browser_type_launch_args.get("env", os.environ))
    firefox = launch_browser(env={
        **env,
        "MOZ_LOG": "timestamp,sync,MediaTrackGraph:4,DataChannel:4",
        "MOZ_LOG_FILE": str(firefox_lifecycle_logs / "gecko"),
    })
    try:
        yield firefox
    finally:
        firefox.close()


def _observe_firefox_native_release(
    log_dir: Path, offsets: Mapping[Path, int], deadline: float,
) -> dict[str, object]:
    graphs: dict[str, str] = {}
    channels: dict[str, str] = {}
    opened_channels: set[str] = set()
    while time.monotonic() <= deadline:
        for path in log_dir.glob("gecko*.moz_log"):
            with path.open("r", encoding="utf-8", errors="replace") as log:
                log.seek(offsets.get(path, 0))
                for line in log:
                    process = line.partition(" UTC - ")[2].partition(": ")[0]
                    if started := _FIREFOX_GRAPH_STARTED.search(line):
                        graphs[f"{process}/{started[1]}"] = "started"
                    elif active := _FIREFOX_GRAPH_ACTIVE.search(line):
                        graphs[f"{process}/{active[1]}"] = "active"
                    elif idle := _FIREFOX_GRAPH_IDLE.search(line):
                        graphs[f"{process}/{idle[1]}"] = "idle"
                    elif channel := _FIREFOX_CHANNEL_STATE.search(line):
                        key = f"{process}/{channel[1]}"
                        channels[key] = channel[2]
                        if channel[2] == "open":
                            opened_channels.add(key)
        complete = bool(graphs) and set(graphs.values()) == {"idle"} and bool(opened_channels)
        if complete and all(state == "closed" for state in channels.values()):
            return {"withinDeadline": time.monotonic() <= deadline, "graphs": graphs, "channels": channels}
        time.sleep(0.01)
    return {"withinDeadline": False, "graphs": graphs, "channels": channels}

_LIFECYCLE_PROBE = """
(() => {
  // The unmount test navigates to this same-origin inert document so
  // window.name can carry the final synchronous pagehide snapshot across.
  if (location.pathname === "/health") return;
  const state = {
    peers: [], channels: [], tracks: [], contexts: [],
    // The track-processor producer's own native resources: its workers, and the
    // clones of microphone tracks it reads. Clones are stopped by the producer,
    // not the conversation, so they are kept apart from `tracks`.
    workers: [], clones: [],
    generators: [],
    duplicateListenerAdds: 0, listenerAdds: 0,
    lifecycleListenerAdds: 0, voiceStarts: 0,
    // What the app said went wrong, with the cause it throws away. See the
    // console.error wrapper below for why reading it here is the only way.
    connectionFailures: [],
  };
  const peerObjects = [];
  const channelObjects = [];
  const trackObjects = [];
  const contextObjects = [];
  const cloneObjects = [];
  const generatorObjects = [];
  const generatorIds = new WeakMap();
  const cloneRecords = new WeakMap();
  const readableClones = new WeakMap();
  // The native-marked producer reads the clone through clone -> MediaStreamSource
  // -> capture-render worklet -> MediaStreamAudioDestinationNode, and builds its
  // track processor on the destination's track. These follow that chain by
  // object identity back to the clone.
  const workletInputClones = new WeakMap();
  const renderedTrackClones = new WeakMap();
  const workletInputEdges = new WeakMap();
  const renderedTrackEdges = new WeakMap();
  const readableEdges = new WeakMap();
  const relayInputs = new WeakMap();
  const NativeStreamDestination = window.MediaStreamAudioDestinationNode;
  const contextRecords = new WeakMap();
  const fixtureContexts = new WeakSet();
  const localTracks = new WeakSet();
  const remoteTracks = new WeakSet();
  const analyserNodes = new WeakSet();
  const workletNodes = new WeakSet();
  const trackIds = new WeakMap();
  const remoteTrackOwners = new WeakMap();
  const targetIds = new WeakMap();
  const listenerIds = new WeakMap();
  const listenerKeys = new Set();
  let nextTargetId = 1;
  let nextListenerId = 1;
  let nextResourceId = 1;
  let nextSourceId = 1;

  const dynamic = () => {
    try {
      return (0, eval)(`({
        captureKind: typeof window.__therapyCaptureKind === "string"
          ? window.__therapyCaptureKind : null,
        captureActive: typeof captureActive === "boolean" ? captureActive : null,
        captureStreamMode: typeof captureStreamMode === "string" ? captureStreamMode : null,
        pushToTalk: typeof pushToTalk === "boolean" ? pushToTalk : null,
        queuedAudioTurns: typeof queuedAudioTurns !== "undefined" ? queuedAudioTurns.length : null,
        audioTurnOutbox: typeof audioTurnOutbox !== "undefined" ? audioTurnOutbox.size : null,
      })`);
    } catch {
      return {
        captureKind: null, captureActive: null, captureStreamMode: null,
        pushToTalk: null, queuedAudioTurns: null, audioTurnOutbox: null,
      };
    }
  };
  // capture-v62's held capture and pending uploads: ledger turns not yet published
  // or acknowledged, and published ones still in the outbox. Null on v61.
  const v62State = () => {
    const capture = window.__v62CaptureProbe;
    if (!capture || capture.workers === 0) return null;
    let outbox = [];
    try {
      outbox = (0, eval)(
        "typeof audioTurnOutbox !== 'undefined' ? [...audioTurnOutbox.keys()] : []"
      );
    } catch {}
    return {
      held: capture.held(),
      pendingUploads: [...new Set([...capture.ledgerPending(), ...outbox])],
    };
  };
  const snapshot = () => ({
    ...state,
    v62: v62State(),
    peers: state.peers.map((record, index) => ({
      ...record, readyState: peerObjects[index].connectionState,
    })),
    channels: state.channels.map((record, index) => ({
      ...record, readyState: channelObjects[index].readyState,
    })),
    tracks: state.tracks.map((record, index) => ({
      ...record, readyState: trackObjects[index].readyState,
    })),
    contexts: state.contexts.map((record, index) => ({
      ...record, readyState: contextObjects[index].state,
      fixtureOwned: fixtureContexts.has(contextObjects[index]),
    })),
    clones: state.clones.map((record, index) => ({
      ...record, readyState: cloneObjects[index].readyState,
    })),
    generators: state.generators.map((record, index) => ({
      ...record, readyState: generatorObjects[index].readyState,
    })),
    ...dynamic(),
  });
  const persist = () => {
    try {
      const serialized = JSON.stringify({ therapyLifecycle: snapshot() });
      window.name = serialized;
      window.__voiceLifecyclePublish?.(serialized);
    } catch {}
  };
  window.__voiceLifecycle = state;
  window.__voiceLifecycleSnapshot = snapshot;
  window.__voiceLifecycleRegisterFixtureContext = (context) => {
    fixtureContexts.add(context);
    persist();
  };

  // The app names the stage it failed at and then loses the reason. Its
  // reporter builds a ConnectionAttemptError around the real error and logs
  // the wrapper, so what reaches any console reader is "Connection failed at
  // peer_setup" -- a sentence with at least three different causes behind it
  // (the offer request timing out, the server refusing it, the fetch throwing)
  // that are indistinguishable from outside. The cause is still hanging off
  // the wrapper as `.cause`; nothing reads it. Reading it here costs one
  // wrapper and turns a symptom into a name.
  const nativeConsoleError = console.error.bind(console);
  console.error = (...args) => {
    const [note, error] = args;
    if (typeof note === "string" && note.startsWith("[connection attempt ")) {
      const cause = error?.cause;
      state.connectionFailures.push({
        note,
        name: error?.name ?? null,
        message: error?.message ?? null,
        causeName: cause?.name ?? null,
        // String() rather than `.message`, because a fetch rejection is not
        // always an Error and a cause that is not one still says something.
        causeMessage: cause === undefined ? null : String(cause?.message ?? cause),
      });
      persist();
    }
    return nativeConsoleError(...args);
  };

  const nativeAdd = EventTarget.prototype.addEventListener;
  const nativeRemove = EventTarget.prototype.removeEventListener;
  EventTarget.prototype.addEventListener = function (type, listener, options) {
    if (listener && (typeof listener === "function" || typeof listener === "object")) {
      let targetId = targetIds.get(this);
      if (!targetId) {
        targetId = nextTargetId++;
        targetIds.set(this, targetId);
      }
      let id = listenerIds.get(listener);
      if (!id) {
        id = nextListenerId++;
        listenerIds.set(listener, id);
      }
      const capture = typeof options === "boolean" ? options : Boolean(options?.capture);
      const key = `${targetId}:${type}:${id}:${capture}`;
      state.listenerAdds += 1;
      if (this === document && type === "visibilitychange") {
        state.lifecycleListenerAdds += 1;
      }
      if (listenerKeys.has(key)) state.duplicateListenerAdds += 1;
      else listenerKeys.add(key);
    }
    persist();
    return nativeAdd.call(this, type, listener, options);
  };
  EventTarget.prototype.removeEventListener = function (type, listener, options) {
    const targetId = targetIds.get(this);
    const id = listenerIds.get(listener);
    if (targetId && id) {
      const capture = typeof options === "boolean" ? options : Boolean(options?.capture);
      listenerKeys.delete(`${targetId}:${type}:${id}:${capture}`);
    }
    persist();
    return nativeRemove.call(this, type, listener, options);
  };

  const NativePeer = window.RTCPeerConnection;
  window.RTCPeerConnection = class extends NativePeer {
    constructor(...args) {
      super(...args);
      const record = {
        id: nextResourceId++,
        closeCalls: 0,
        // What this peer was actually told to dial. A relay that never came
        // back and a relay that was never asked for read the same off the SDP,
        // and they are different bugs in different places.
        iceServers: (args[0]?.iceServers || []).map((server) => String(server.urls)),
      };
      state.peers.push(record);
      peerObjects.push(this);
      nativeAdd.call(this, "track", (event) => {
        for (const stream of event.streams || []) {
          for (const track of stream.getTracks()) {
            remoteTracks.add(track);
            if (!trackIds.has(track)) trackIds.set(track, nextResourceId++);
            remoteTrackOwners.set(track, record.id);
          }
        }
        persist();
      });
      nativeAdd.call(this, "connectionstatechange", persist);
      // The client refuses to post an offer whose SDP carries no `typ relay`.
      // That sentence covers two different failures: gathering that produced
      // nothing at all, and gathering that produced host candidates while the
      // TURN server declined. Recording which types did arrive separates them,
      // and it is the difference between suspecting the browser and suspecting
      // the relay.
      nativeAdd.call(this, "icegatheringstatechange", () => {
        if (this.iceGatheringState !== "complete") return;
        const sdp = this.localDescription?.sdp || "";
        const typed = sdp.match(/ typ (host|srflx|prflx|relay)/g) || [];
        record.candidateTypes = [...new Set(typed.map((match) => match.slice(5)))];
        persist();
      });
      // Says why a candidate could not be gathered -- an unreachable relay, a
      // refused credential -- straight from the browser. Not every engine
      // fires it; when it stays absent that is silence, not a clean gather.
      nativeAdd.call(this, "icecandidateerror", (event) => {
        (record.iceErrors ||= []).push({
          url: event.url ?? null,
          code: event.errorCode ?? null,
          text: event.errorText ?? null,
        });
        persist();
      });
      persist();
    }
    createDataChannel(...args) {
      const dataChannel = super.createDataChannel(...args);
      const peerRecord = state.peers[peerObjects.indexOf(this)];
      const channelRecord = {
        id: nextResourceId++, ownerPeerId: peerRecord.id, closeCalls: 0,
      };
      state.channels.push(channelRecord);
      channelObjects.push(dataChannel);
      const close = dataChannel.close.bind(dataChannel);
      dataChannel.close = (...closeArgs) => {
        channelRecord.closeCalls += 1;
        const result = close(...closeArgs);
        persist();
        return result;
      };
      nativeAdd.call(dataChannel, "open", persist);
      nativeAdd.call(dataChannel, "close", persist);
      persist();
      return dataChannel;
    }
    addTransceiver(...args) {
      const transceiver = super.addTransceiver(...args);
      const peerRecord = state.peers[peerObjects.indexOf(this)];
      const replaceTrack = transceiver.sender.replaceTrack.bind(transceiver.sender);
      peerRecord.senderTrackId = null;
      transceiver.sender.replaceTrack = (track) => {
        const result = replaceTrack(track);
        return Promise.resolve(result).then((value) => {
          peerRecord.senderTrackId = track ? (trackIds.get(track) ?? null) : null;
          persist();
          return value;
        });
      };
      return transceiver;
    }
    close(...args) {
      state.peers[peerObjects.indexOf(this)].closeCalls += 1;
      const result = super.close(...args);
      persist();
      return result;
    }
  };

  const nativeGetUserMedia = navigator.mediaDevices.getUserMedia.bind(
    navigator.mediaDevices
  );
  navigator.mediaDevices.getUserMedia = async (...args) => {
    const stream = await nativeGetUserMedia(...args);
    for (const track of stream.getTracks()) {
      localTracks.add(track);
      const record = { id: nextResourceId++, stopCalls: 0 };
      trackIds.set(track, record.id);
      state.tracks.push(record);
      trackObjects.push(track);
      const stop = track.stop.bind(track);
      track.stop = (...stopArgs) => {
        record.stopCalls += 1;
        const result = stop(...stopArgs);
        persist();
        return result;
      };
      persist();
    }
    return stream;
  };

  const NativeAudioContext = window.AudioContext || window.webkitAudioContext;
  const ContextProxy = new Proxy(NativeAudioContext, {
    construct(target, args) {
      const context = Reflect.construct(target, args, target);
      const record = {
        id: nextResourceId++,
        closeCalls: 0,
        closeSettled: false,
        closeRejected: false,
        sampleRate: context.sampleRate,
        sources: [],
        worklets: [],
      };
      state.contexts.push(record);
      contextObjects.push(context);
      contextRecords.set(context, record);
      const createAnalyser = context.createAnalyser.bind(context);
      context.createAnalyser = (...analyserArgs) => {
        const analyser = createAnalyser(...analyserArgs);
        analyserNodes.add(analyser);
        return analyser;
      };
      const createSource = context.createMediaStreamSource.bind(context);
      context.createMediaStreamSource = (stream, ...sourceArgs) => {
        const source = createSource(stream, ...sourceArgs);
        const tracks = stream.getTracks();
        // A render graph reads a clone, which counts as the microphone it was cloned from.
        const clones = tracks.map((track) => cloneRecords.get(track));
        const kind = tracks.some((track, index) => localTracks.has(track) || clones[index]?.local)
          ? "local"
          : tracks.some((track) => remoteTracks.has(track)) ? "remote" : "unknown";
        const sourceRecord = {
          id: nextSourceId++,
          kind,
          trackIds: tracks.map((track, index) => trackIds.get(track) ?? clones[index]?.originTrackId ?? null),
          cloneIds: clones.map((clone) => clone?.id ?? null),
          generatorIds: tracks.map((track) => generatorIds.get(track) ?? null),
          ownerPeerIds: [
            ...new Set(
              tracks
                .map((track) => remoteTrackOwners.get(track))
                .filter((owner) => owner !== undefined),
            ),
          ],
          connectTargets: [],
          disconnectCalls: 0,
        };
        record.sources.push(sourceRecord);
        for (const track of tracks) {
          if (track.writable) relayInputs.set(track.writable, { contextId: record.id, source: sourceRecord });
        }
        const sourceClone = clones.find(Boolean);
        const connect = source.connect.bind(source);
        source.connect = (targetNode, ...connectArgs) => {
          const targetKind = workletNodes.has(targetNode)
            ? "worklet"
            : analyserNodes.has(targetNode) ? "analyser" : "other";
          sourceRecord.connectTargets.push(targetKind);
          if (targetKind === "worklet") {
            if (sourceClone) workletInputClones.set(targetNode, sourceClone);
            const edge = workletInputEdges.get(targetNode) ?? { contextId: record.id, sourceIds: [] };
            edge.sourceIds.push(sourceRecord.id);
            workletInputEdges.set(targetNode, edge);
          }
          persist();
          return connect(targetNode, ...connectArgs);
        };
        const disconnect = source.disconnect.bind(source);
        source.disconnect = (...disconnectArgs) => {
          sourceRecord.disconnectCalls += 1;
          const result = disconnect(...disconnectArgs);
          persist();
          return result;
        };
        persist();
        return source;
      };
      const close = context.close.bind(context);
      context.close = (...closeArgs) => {
        record.closeCalls += 1;
        const result = close(...closeArgs);
        window.__voiceLifecycleObserveClose?.(record.id, result);
        persist();
        void Promise.resolve(result).then(
          () => { record.closeSettled = true; persist(); },
          () => { record.closeRejected = true; persist(); },
        );
        return result;
      };
      nativeAdd.call(context, "statechange", persist);
      persist();
      return context;
    },
  });
  window.AudioContext = ContextProxy;
  if (window.webkitAudioContext) window.webkitAudioContext = ContextProxy;

  const NativeAudioWorkletNode = window.AudioWorkletNode;
  window.AudioWorkletNode = new Proxy(NativeAudioWorkletNode, {
    construct(target, args) {
      const node = Reflect.construct(target, args, target);
      workletNodes.add(node);
      const connectWorklet = node.connect.bind(node);
      node.connect = (targetNode, ...connectArgs) => {
        const result = connectWorklet(targetNode, ...connectArgs);
        const clone = workletInputClones.get(node);
        if (NativeStreamDestination && targetNode instanceof NativeStreamDestination) {
          for (const track of targetNode.stream.getTracks()) {
            if (clone) renderedTrackClones.set(track, clone);
            renderedTrackEdges.set(track, workletInputEdges.get(node));
          }
        }
        return result;
      };
      const record = contextRecords.get(args[0]);
      if (record) record.worklets.push({ id: nextResourceId++, processor: args[1] });
      persist();
      return node;
    },
  });

  const nativeClone = MediaStreamTrack.prototype.clone;
  MediaStreamTrack.prototype.clone = function (...args) {
    const clone = Reflect.apply(nativeClone, this, args);
    const origin = cloneRecords.get(this);
    const record = {
      id: nextResourceId++,
      originTrackId: origin ? origin.originTrackId : (trackIds.get(this) ?? null),
      local: origin ? origin.local : localTracks.has(this),
      stopCalls: 0,
    };
    state.clones.push(record);
    cloneObjects.push(clone);
    cloneRecords.set(clone, record);
    const stop = clone.stop.bind(clone);
    clone.stop = (...stopArgs) => {
      record.stopCalls += 1;
      const result = stop(...stopArgs);
      persist();
      return result;
    };
    persist();
    return clone;
  };
  if (window.MediaStreamTrackGenerator) {
    window.MediaStreamTrackGenerator = new Proxy(window.MediaStreamTrackGenerator, {
      construct(target, args, newTarget) {
        const generator = Reflect.construct(target, args, newTarget);
        const record = { id: nextResourceId++, stopCalls: 0 };
        state.generators.push(record);
        generatorObjects.push(generator);
        generatorIds.set(generator, record.id);
        const stop = generator.stop.bind(generator);
        generator.stop = (...stopArgs) => {
          record.stopCalls += 1;
          const result = stop(...stopArgs);
          persist();
          return result;
        };
        persist();
        return generator;
      },
    });
  }
  if (window.MediaStreamTrackProcessor) {
    window.MediaStreamTrackProcessor = new Proxy(window.MediaStreamTrackProcessor, {
      construct(target, args) {
        const processor = Reflect.construct(target, args, target);
        const track = args[0]?.track;
        const clone = cloneRecords.get(track) ?? renderedTrackClones.get(track);
        if (clone) readableClones.set(processor.readable, clone);
        const edge = renderedTrackEdges.get(track);
        if (edge) readableEdges.set(processor.readable, edge);
        return processor;
      },
    });
  }
  window.Worker = new Proxy(window.Worker, {
    construct(target, args) {
      const worker = Reflect.construct(target, args, target);
      if (!String(args[0] ?? "").includes("mic-capture-worker.js")) return worker;
      const record = { id: nextResourceId++, terminateCalls: 0, sources: [] };
      state.workers.push(record);
      const post = worker.postMessage.bind(worker);
      worker.postMessage = (message, ...rest) => {
        const result = post(message, ...rest);
        const attach = message?.cmd === "attach" || message?.type === "attach";
        if (!attach) return result;
        const transfer = Array.isArray(rest[0]) ? rest[0] : rest[0]?.transfer;
        const transferred = (stream) => stream && transfer?.includes(stream);
        if (!transferred(message.readable)) return result;
        const relay = message.sourceMarkers === true
          || message.relayReadable != null || message.relayWritable != null;
        if (relay && (!transferred(message.relayReadable) || !transferred(message.relayWritable))) {
          return result;
        }
        const clone = readableClones.get(relay ? message.relayReadable : message.readable);
        const edge = readableEdges.get(message.readable);
        const input = relay ? relayInputs.get(message.relayWritable) : null;
        if (relay && (!input || edge?.contextId !== input.contextId
          || !edge.sourceIds.includes(input.source.id))) return result;
        if (clone && input) {
          Object.assign(input.source, {
            kind: clone.local ? "local" : "unknown",
            trackIds: [clone.originTrackId],
            cloneIds: [clone.id],
          });
        }
        if (clone) {
          record.sources.push({
            id: nextSourceId++,
            kind: clone.local ? "local" : "unknown",
            trackIds: [clone.originTrackId],
            cloneIds: [clone.id],
            renderContextId: edge?.contextId ?? null,
            renderSourceIds: edge ? [...edge.sourceIds] : [],
          });
          persist();
        }
        return result;
      };
      const terminate = worker.terminate.bind(worker);
      worker.terminate = (...terminateArgs) => {
        record.terminateCalls += 1;
        const result = terminate(...terminateArgs);
        persist();
        return result;
      };
      persist();
      return worker;
    },
  });

  document.addEventListener("therapy:voice-start", () => {
    state.voiceStarts += 1;
    persist();
  });
  // capture-v62 dispatches neither: its gestures as its capture worker receives them.
  (window.__v62CaptureListeners ||= []).push((record) => {
    if (record.kind !== "start") return;
    state.voiceStarts += 1;
    persist();
  });
  persist();
})();
"""


def _snapshot(page: Page) -> Mapping[str, object]:
    assert_v62_capture_probe_clean(page)
    return cast(
        "Mapping[str, object]",
        page.evaluate("() => window.__voiceLifecycleSnapshot()"),
    )


def _start_conversation(page: Page, server: str, *, microphone_probe: str = "") -> None:
    page.add_init_script(microphone_probe + _LIFECYCLE_PROBE + V62_CAPTURE_PROBE)
    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    try:
        # "Acquired" = there EXISTS a peer that reached `connected` and a channel
        # that reached `open`, while #status says "listening". We do NOT require
        # `peers.length === 1`/`channels.length === 1`: the app's ICE recovery
        # (startConversation, app.js:3772) may open a second RTCPeerConnection
        # when the local TURN/STUN relay times out (code 701, "no relay candidate")
        # — a closing old peer and a connecting new one coexist briefly, so a
        # strict length===1 conjunction races the recovery and reds the test
        # before the AC-10 lifecycle assertions run. The product is
        # correct in that window; we wait on the live connection, not the array
        # length. NOTE: `window.__voiceLifecycle.peers`/`channels` are raw records
        # with NO `readyState` — that field exists only in the snapshot projection
        # `__voiceLifecycleSnapshot()` (L74-89). So we read the snapshot, not the
        # live object. This does not weaken the lifecycle gate (RCA: VERIFICATION.md
        # 2026-08-27 AC-10 entry).
        page.wait_for_function(
            """() => {
              const snap = window.__voiceLifecycleSnapshot();
              if (!snap || !snap.peers || !snap.channels) return false;
              if (document.querySelector("#status")?.textContent !== "listening") return false;
              const peerOk = snap.peers.some((p) => p.readyState === "connected");
              const chanOk = snap.channels.some((c) => c.readyState === "open");
              return peerOk && chanOk;
            }""",
            timeout=_CONNECT_CEILING_MS,
        )
    except PlaywrightTimeoutError:
        # The wait is a conjunction of three conditions and the timeout says
        # only that it never held. Which one held out decides the whole
        # investigation: a lagging label is a UI defect, a "listening" with no
        # peer is a correctness one, and all three empty means connect() never
        # ran at all. The snapshot carries the peer and channel; #status is the
        # missing third, so read it before failing.
        status = cast(
            "str",
            page.evaluate(
                "() => document.querySelector('#status')?.textContent ?? '<absent>'"
            ),
        )
        # connect() waits for the page to be visible before it asks for the
        # microphone, and that wait has no ceiling. If the page is hidden here,
        # that says not merely that something blocked but what was entitled to.
        visibility = cast("str", page.evaluate("() => document.visibilityState"))
        raise AssertionError(
            "the real conversation never acquired its peer and data channel; "
            f"status={status!r} visibility={visibility!r} snapshot={_snapshot(page)}"
        ) from None


def _begin_held_recording(page: Page, *, trusted: bool = False) -> None:
    if not trusted:
        mic = page.locator("#mic")
        box = mic.bounding_box()
        assert box is not None, "the microphone halo was not on screen"
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        cast("PointerDispatcher", mic).dispatch_event(
            "pointerdown",
            {
                "pointerId": 23,
                "isPrimary": True,
                "button": 0,
                "buttons": 1,
                "clientX": x,
                "clientY": y,
            },
        )
    with trusted_mic_press(page) if trusted else nullcontext():
        page.wait_for_function(
            "() => window.__voiceLifecycle.voiceStarts === 1", timeout=10_000
        )
        page.wait_for_function(
            """() => {
              const value = window.__voiceLifecycleSnapshot();
              if (value.v62) {
                return value.v62.held.length === 1 && value.v62.pendingUploads.length === 1;
              }
              return value.captureActive === true && value.audioTurnOutbox === 1;
            }""",
            timeout=15_000,
        )


def _wait_for_live_render_edge(page: Page) -> None:
    page.wait_for_function(
        """() => {
          const snapshot = window.__voiceLifecycleSnapshot();
          return snapshot.contexts.some(context =>
            context.readyState === "running" && context.closeCalls === 0
            && context.worklets.some(worklet => worklet.processor === "capture-render")
            && context.sources.some(source =>
              source.kind === "local" && source.disconnectCalls === 0
              && source.connectTargets.includes("worklet")
              && source.cloneIds.some(id => snapshot.clones.some(clone =>
                clone.id === id && clone.readyState === "live" && clone.stopCalls === 0))));
        }""",
        timeout=8_000,
    )


def _prime_sounded_capture(page: Page) -> None:
    page.evaluate("""() => {
      const button = document.createElement("button");
      button.id = "e2e-start-fixture-audio";
      button.textContent = "Start fixture audio";
      button.style.cssText = "position:fixed;top:0;left:0;z-index:2147483647";
      button.addEventListener("pointerdown", event => {
        if (!event.isTrusted) return;
        void startVoiceInput();
        void window.__voiceAudioContext?.resume();
      }, {once: true});
      document.body.append(button);
    }""")
    button = page.locator("#e2e-start-fixture-audio")
    button.click()
    button.evaluate("button => button.remove()")
    _wait_for_live_render_edge(page)
    page.wait_for_function("() => window.__voiceAudioContext.state === 'running'", timeout=8_000)
    page.evaluate("""() => new Promise((resolve, reject) => {
      const port = captureGraph.node.port;
      const timeout = setTimeout(() => {
        port.removeEventListener("message", observe);
        reject(new Error("no render quantum before the sounded hold"));
      }, 5000);
      const observe = ({data}) => {
        if (data?.type !== "render-frame" || data.sourceEpoch == null) return;
        clearTimeout(timeout);
        port.removeEventListener("message", observe);
        resolve();
      };
      port.addEventListener("message", observe);
    })""")


_DURABLE_CAPTURE_IDS = """async () => {
  const catalogue = await indexedDB.databases();
  if (!catalogue.some(entry => entry.name === "therapy-voice-capture-v62")) return [];
  const [{canRetryDraft}, {normalizePcm, pcmDigest}, {OrderedDispatch}] = await Promise.all([
    import("/capture-v62/recovery-store.js"), import("/capture-v62/capture-pcm.js"),
    import("/capture-v62/ordered-dispatch.js"),
  ]);
  const database = await new Promise((resolve, reject) => {
    const request = indexedDB.open("therapy-voice-capture-v62");
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  try {
    const names = ["records", "checkpoints", "checkpoint-pcm", "publications", "revocations"];
    if (!names.every(name => database.objectStoreNames.contains(name))) return [];
    const tx = database.transaction(names, "readonly");
    const read = name => new Promise((resolve, reject) => {
      const request = tx.objectStore(name).getAll();
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
    const [records, checkpoints, audio, publications, revocations] = await Promise.all(names.map(read));
    const revoked = new Set(revocations.map(row => row.id));
    const pinned = new Set(publications.map(intent => intent.id));
    const replaced = new Set(records.flatMap(record => record.ids ?? [record.id]));
    const heard = (pcm, rate) => pcm instanceof Int16Array && pcm.length > 0
      && Number.isSafeInteger(rate) && rate >= 8000 && rate <= 192000
      && normalizePcm(pcm, rate).some(sample => sample !== 0);
    const fresh = createdAt => Number.isFinite(createdAt) && Date.now() - createdAt <= 60 * 60 * 1000;
    const result = [];
    for (const record of records) {
      const ids = record.ids;
      if (!Array.isArray(ids) || !ids.length || ids.some(id => typeof id !== "string" || !id || revoked.has(id))
        || !record.session || !fresh(record.createdAt)) continue;
      const effect = record.effect;
      const intent = record.intent;
      if (intent && (typeof intent.turnId !== "string" || !intent.turnId || ids.includes(intent.turnId)
        || intent.recoveryId !== record.id || intent.owner !== record.owner || intent.session !== record.session
        || intent.rate !== 16000 || !heard(intent.pcm, intent.rate)
        || await pcmDigest(intent.pcm) !== intent.digest)) continue;
      if (effect.type === "checkpoint-draft") {
        if (record.checkpointProofVersion === 1 && effect.canSend === true && intent) result.push(...ids);
        continue;
      }
      if (!canRetryDraft(record)) continue;
      let pcm = effect.pcm;
      if (!(pcm instanceof Int16Array)) continue;
      if (effect.missingPcm?.length) {
        let first = 0;
        const parts = [];
        let valid = true;
        for (const gap of effect.missingPcm) {
          const invalidGap = gap.undeliveredSamples === undefined ? gap.end <= gap.first
            : !Number.isSafeInteger(gap.undeliveredSamples) || gap.undeliveredSamples <= 0 || gap.end !== gap.first;
          if (!Number.isSafeInteger(gap.first) || !Number.isSafeInteger(gap.end)
            || gap.first < first || gap.end > pcm.length || invalidGap) { valid = false; break; }
          parts.push(pcm.subarray(first, gap.first));
          first = gap.end;
        }
        if (!valid) continue;
        parts.push(pcm.subarray(first));
        pcm = new Int16Array(parts.reduce((n, part) => n + part.length, 0));
        let offset = 0;
        for (const part of parts) { pcm.set(part, offset); offset += part.length; }
      }
      if (heard(pcm, effect.rate)
        && (!intent || await pcmDigest(normalizePcm(pcm, effect.rate)) === intent.digest)) result.push(...ids);
    }
    for (const stamp of checkpoints) {
      const {id, safe, first, end} = stamp;
      if (revoked.has(id) || pinned.has(id) || replaced.has(id)
        || stamp.checkpointProofVersion !== 1 || stamp.granted !== true || !stamp.session
        || stamp.releaseUs !== null || stamp.nativeReleaseUs != null || !fresh(stamp.createdAt)
        || !Number.isSafeInteger(first) || !Number.isSafeInteger(end) || first < 0 || end <= first
        || !safe || !Number.isSafeInteger(safe.first) || !Number.isSafeInteger(safe.end)
        || safe.first < first || safe.end > end || safe.first >= safe.end) continue;
      const chunks = audio.filter(chunk => chunk.id === id).sort((x, y) => x.first - y.first);
      let covered = first;
      let valid = true;
      const pcm = new Int16Array(end - first);
      for (const chunk of chunks) {
        if (chunk.first !== covered || !(chunk.pcm instanceof Int16Array)
          || covered + chunk.pcm.length > end) { valid = false; break; }
        pcm.set(chunk.pcm, covered - first);
        covered += chunk.pcm.length;
      }
      if (valid && covered === end && heard(pcm.slice(safe.first - first, safe.end - first), stamp.rate)) result.push(id);
    }
    for (const intent of publications) {
      if (revoked.has(intent.id)) continue;
      const dispatcher = new OrderedDispatch();
      if (dispatcher.join({v62: [intent], legacy: []}) && dispatcher.ordinal(intent.id) > 0
        && heard(intent.pcm, intent.rate) && await pcmDigest(intent.pcm) === intent.digest) result.push(intent.id);
    }
    return [...new Set(result)];
  } finally { database.close(); }
}"""


def _v62_durably_queued(page: Page) -> list[str]:
    """Original IDs whose stored audio can actually be recovered and resent."""
    return cast("list[str]", page.evaluate(_DURABLE_CAPTURE_IDS))


_FIREFOX_SOUNDED_KEEP_ALIVE = """
window.__keepMicAlive = (context, destination) => {
  const oscillator = context.createOscillator();
  const gain = context.createGain();
  // Keep the channel present with a peak below half an Int16 count.
  gain.gain.value = 1 / 131072;
  oscillator.connect(gain).connect(destination);
  oscillator.start();
};
window.addEventListener("pagehide", event => {
  const context = window.__voiceAudioContext;
  if (event.isTrusted && context && context.state !== "closed") void context.close();
});
"""


_SOUNDED_HOLD_PROBE = """
(() => {
  const probe = window.__soundedHold = {playback: null, firstInput: null, turns: {}};
  document.addEventListener("pointerdown", event => {
    if (event.isTrusted && document.getElementById("mic")?.contains(event.target)) {
      void window.__voiceAudioContext.resume().catch(error => { probe.resumeError = String(error); });
    }
  }, true);
  window.Worker = new Proxy(window.Worker, {
    construct(target, args) {
      const worker = Reflect.construct(target, args, target);
      if (!String(args[0]).includes("/capture-v62/mic-capture-worker.js")) return worker;
      const turn = id => probe.turns[id] ??= {};
      const post = worker.postMessage.bind(worker);
      worker.postMessage = (message, ...rest) => {
        if (message.type === "policy") turn(message.id).granted = message.granted;
        if (message.type === "checkpoint-ack") {
          const record = turn(message.id);
          const {checkpointRevision, committed} = message;
          record.ack = {checkpointRevision, committed, at: performance.now()};
          const checkpoint = record.checkpoint;
          if (committed && checkpoint?.revision === checkpointRevision
            && checkpoint.retryProved && checkpoint.granted && checkpoint.session) {
            record.provenCommit = {checkpoint, ack: record.ack};
          }
        }
        return post(message, ...rest);
      };
      worker.addEventListener("message", ({data}) => {
        const effect = data?.effect;
        const at = performance.now();
        if (effect?.type === "level" && effect.level > 0 && probe.playback?.startedAt != null) {
          probe.firstInput ??= {source: effect.source, level: effect.level, at};
        } else if (effect?.type === "sound") {
          turn(effect.id).sound ??= {source: effect.source, sample: effect.sample, at};
        } else if (effect?.type === "checkpoint") {
          const {source, revision, granted, session, safe, retryProved, raw} = effect;
          turn(effect.id).checkpoint = {source, revision, granted, session, safe,
            retryProved, first: raw.first, end: raw.end, at};
        }
      });
      return worker;
    },
  });
})();
"""


_WAIT_FOR_SOUNDED_CHECKPOINT = f"""async ([id, clip]) => {{
  const probe = window.__soundedHold;
  if (!probe.playback) {{
    const playback = probe.playback = {{requestedAt: performance.now()}};
    void window.__playVoiceFixture(clip, () => {{ playback.startedAt = performance.now(); }})
      .then(() => {{ playback.endedAt = performance.now(); }},
        error => {{ playback.error = String(error); }});
  }}
  const turn = probe.turns[id];
  return probe.playback.startedAt != null && turn?.provenCommit != null
    && (turn.sound == null || turn.sound.at >= probe.playback.startedAt)
    && (turn.sound != null || probe.firstInput?.source === turn.provenCommit.checkpoint.source)
    && (await ({_DURABLE_CAPTURE_IDS})()).includes(id);
}}"""


def _call_count(resource: Mapping[str, object], key: str) -> int:
    """Read one numeric resource field from a browser snapshot."""
    return int(cast("SupportsInt", resource[key]))


def _resources(snapshot: Mapping[str, object], key: str) -> list[Mapping[str, object]]:
    """Return one append-only native-resource registry from the probe."""
    return cast("list[Mapping[str, object]]", snapshot[key])


def _source_records(context: Mapping[str, object]) -> list[Mapping[str, object]]:
    """Return source attachments recorded for one AudioContext."""
    return cast("list[Mapping[str, object]]", context["sources"])


def _recorded_ids(resource: Mapping[str, object], key: str) -> set[int]:
    """Return non-null native identities from one probe record."""
    return {
        int(cast("SupportsInt", value))
        for value in cast("list[object]", resource[key])
        if value is not None
    }


def _context_role(context: Mapping[str, object]) -> str:
    """Classify a live graph by witnessed native source edges."""
    sources = _source_records(context)
    worklets = cast("list[Mapping[str, object]]", context["worklets"])
    edges = {
        (str(source["kind"]), str(target))
        for source in sources
        for target in cast("list[object]", source["connectTargets"])
    }
    if worklets and ("local", "worklet") in edges:
        return "capture"
    if not worklets and ("local", "analyser") in edges:
        return "microphone_meter"
    if not worklets and ("remote", "analyser") in edges:
        return "reply_analyser"
    if worklets and not sources:
        return "standby"
    return "unexpected"


def _worker_sources(worker: Mapping[str, object]) -> list[Mapping[str, object]]:
    """Return the microphone clones one capture worker was handed."""
    return cast("list[Mapping[str, object]]", worker["sources"])


def _producer_role(worker: Mapping[str, object]) -> str:
    """Classify a capture worker by the microphone sources it was handed."""
    sources = _worker_sources(worker)
    if any(source.get("kind") == "local" for source in sources):
        return "capture"
    return "standby" if not sources else "unexpected"


def _clone_live(clone: Mapping[str, object]) -> bool:
    return _call_count(clone, "stopCalls") == 0 and clone.get("readyState") == "live"


def _terminally_released(
    resource: Mapping[str, object], *, release_key: str, terminal_state: str
) -> bool:
    """Return whether a native resource was released once and is terminal."""
    return (
        _call_count(resource, release_key) == 1
        and resource.get("readyState") == terminal_state
    )


def _context_released(context: Mapping[str, object], *, require_terminal: bool) -> bool:
    """Check synchronous unmount release or fully observable live-realm release."""
    if _call_count(context, "closeCalls") != 1:
        return False
    if not require_terminal:
        return True
    return (
        context.get("readyState") == "closed"
        and context.get("closeSettled") is True
        and context.get("closeRejected") is False
    )


def _expected_capture_kind(browser_name: str) -> str:
    """The producer the app picks on this engine: the track processor on Chromium,
    the AudioWorklet everywhere else (the gate's Firefox lane included)."""
    return "mstp" if browser_name == "chromium" else "worklet"


def _recorder_witnesses(
    before: Mapping[str, object], *, capture_kind: str
) -> dict[str, bool]:
    """G-8 witnesses that the producer this engine runs was really recording."""
    if capture_kind == "mstp":
        # The track processor's recorder is a worker reading a clone of the
        # microphone, not an AudioContext graph.
        before_workers = _resources(before, "workers")
        return {
            "producer_witness": bool(before_workers),
            "clone_witness": bool(_resources(before, "clones")),
            "source_edge_witness": any(
                _worker_sources(worker) for worker in before_workers
            ),
            "capture_edge_witness": any(
                _producer_role(worker) == "capture" for worker in before_workers
            ),
        }
    before_contexts = _resources(before, "contexts")
    return {
        "context_witness": bool(before_contexts),
        "source_edge_witness": any(
            _source_records(context) for context in before_contexts
        ),
        "capture_edge_witness": any(
            _context_role(context) == "capture" for context in before_contexts
        ),
    }


def _base_checks(
    before: Mapping[str, object],
    snapshot: Mapping[str, object],
    *,
    capture_kind: str,
) -> dict[str, bool]:
    """Checks shared by every lifecycle exit, including G-8 witnesses."""
    # capture-v62: the held capture is the gesture its ledger armed, and a pending
    # upload a ledger turn not yet published or acknowledged.
    before_v62 = cast("Mapping[str, object] | None", before.get("v62"))
    after_v62 = cast("Mapping[str, object] | None", snapshot.get("v62"))
    return {
        "peer_witness": bool(_resources(before, "peers")),
        "channel_witness": bool(_resources(before, "channels")),
        "track_witness": bool(_resources(before, "tracks")),
        "capture_kind_witness": before.get("captureKind") == capture_kind,
        **_recorder_witnesses(before, capture_kind=capture_kind),
        "listener_add_witness": _call_count(before, "listenerAdds") > 0,
        "held_capture_witness": before.get("captureActive") is True
        if before_v62 is None
        else len(cast("list[str]", before_v62["held"])) == 1,
        "pending_upload_witness": before.get("audioTurnOutbox") == 1
        if before_v62 is None
        else len(cast("list[str]", before_v62["pendingUploads"])) == 1,
        "no_duplicate_listener_adds": snapshot.get("duplicateListenerAdds") == 0,
        "capture_released": snapshot.get("captureActive") is False
        and (after_v62 is None or after_v62["held"] == []),
        "upload_queues_empty": (
            snapshot.get("queuedAudioTurns") == 0
            and snapshot.get("audioTurnOutbox") == 0
            and (
                after_v62 is None
                or all(
                    turn in cast("list[str]", snapshot.get("v62DurablyQueued") or [])
                    for turn in cast("list[str]", after_v62["pendingUploads"])
                )
            )
        ),
    }


def _release_payload(
    before: Mapping[str, object],
    snapshot: Mapping[str, object],
    *,
    mechanism: str,
    require_terminal: bool,
    capture_kind: str,
) -> dict[str, object]:
    """Build the fully released lifecycle gate and its measured values."""
    peers = _resources(snapshot, "peers")
    channels = _resources(snapshot, "channels")
    tracks = _resources(snapshot, "tracks")
    contexts = _resources(snapshot, "contexts")
    workers = _resources(snapshot, "workers")
    clones = _resources(snapshot, "clones")
    checks = _base_checks(before, snapshot, capture_kind=capture_kind)
    checks.update(
        {
            "peers_released_once": bool(peers)
            and all(
                _call_count(peer, "closeCalls") == 1
                and (not require_terminal or peer.get("readyState") == "closed")
                for peer in peers
            ),
            "channels_released_once": bool(channels)
            and all(
                _call_count(channel, "closeCalls") == 1
                and (not require_terminal or channel.get("readyState") == "closed")
                for channel in channels
            ),
            "tracks_released_once": bool(tracks)
            and all(
                _call_count(track, "stopCalls") == 1
                and (not require_terminal or track.get("readyState") == "ended")
                for track in tracks
            ),
            "generators_released_once": all(
                _call_count(generator, "stopCalls") == 1
                and (not require_terminal or generator.get("readyState") == "ended")
                for generator in _resources(snapshot, "generators")
            ),
            # On the worklet the recorder is an AudioContext, so one must exist;
            # on the track processor any the page opened (a reply analyser) is
            # still released exactly once.
            "contexts_released_once": (capture_kind == "mstp" or bool(contexts))
            and all(
                _context_released(context, require_terminal=require_terminal)
                for context in contexts
            ),
        }
    )
    if capture_kind == "mstp":
        checks.update(
            {
                "workers_released_once": bool(workers)
                and all(
                    _call_count(worker, "terminateCalls") == 1 for worker in workers
                ),
                "clones_released_once": bool(clones)
                and all(
                    _call_count(clone, "stopCalls") == 1
                    and (not require_terminal or clone.get("readyState") == "ended")
                    for clone in clones
                ),
            }
        )
    return _gate_payload(
        checks,
        mechanism=mechanism,
        before=before,
        snapshot=snapshot,
        require_terminal=require_terminal,
        require_replacement=False,
    )


def _switch_payload(
    before: Mapping[str, object],
    snapshot: Mapping[str, object],
    *,
    capture_kind: str,
) -> dict[str, object]:
    """Build the conversation-switch gate from native identities and edges."""
    before_ids = {
        key: {_call_count(resource, "id") for resource in _resources(before, key)}
        for key in ("peers", "channels", "tracks", "contexts", "workers", "clones")
    }
    current = {
        key: _resources(snapshot, key)
        for key in ("peers", "channels", "tracks", "contexts", "workers", "clones")
    }
    old = {
        key: [
            resource
            for resource in current[key]
            if _call_count(resource, "id") in before_ids[key]
        ]
        for key in current
    }
    new = {
        key: [
            resource
            for resource in current[key]
            if _call_count(resource, "id") not in before_ids[key]
        ]
        for key in current
    }
    old_generator_ids = {
        _call_count(generator, "id") for generator in _resources(before, "generators")
    }
    generators = _resources(snapshot, "generators")
    old_generators = [
        generator for generator in generators
        if _call_count(generator, "id") in old_generator_ids
    ]
    live_peers = [
        peer
        for peer in new["peers"]
        if _call_count(peer, "closeCalls") == 0
        and peer.get("readyState") == "connected"
    ]
    live_channels = [
        channel
        for channel in new["channels"]
        if _call_count(channel, "closeCalls") == 0
        and channel.get("readyState") == "open"
    ]
    live_tracks = [
        track
        for track in new["tracks"]
        if _call_count(track, "stopCalls") == 0 and track.get("readyState") == "live"
    ]
    live_contexts = [
        context
        for context in current["contexts"]
        if _call_count(context, "closeCalls") == 0
        and context.get("readyState") != "closed"
    ]
    roles = {
        name: [context for context in live_contexts if _context_role(context) == name]
        for name in ("capture", "microphone_meter", "reply_analyser", "standby")
    }
    live_workers = [
        worker
        for worker in current["workers"]
        if _call_count(worker, "terminateCalls") == 0
    ]
    capture_workers = [
        worker for worker in live_workers if _producer_role(worker) == "capture"
    ]
    live_clone_ids = {
        _call_count(clone, "id") for clone in current["clones"] if _clone_live(clone)
    }
    before_source_ids = {
        _call_count(source, "id")
        for context in _resources(before, "contexts")
        for source in _source_records(context)
    } | {
        _call_count(source, "id")
        for worker in _resources(before, "workers")
        for source in _worker_sources(worker)
    }

    replacement_peer_id = (
        _call_count(live_peers[0], "id") if len(live_peers) == 1 else None
    )
    replacement_track_id = (
        _call_count(live_tracks[0], "id") if len(live_tracks) == 1 else None
    )

    def active_sources(
        context: Mapping[str, object],
    ) -> list[Mapping[str, object]]:
        return [
            source
            for source in _source_records(context)
            if _call_count(source, "disconnectCalls") == 0
        ]

    def has_replacement_source(
        context: Mapping[str, object], *, kind: str, target: str
    ) -> bool:
        return any(
            _call_count(source, "id") not in before_source_ids
            and source.get("kind") == kind
            and target in cast("list[object]", source["connectTargets"])
            and (
                replacement_track_id in _recorded_ids(source, "trackIds")
                if kind == "local"
                else replacement_peer_id in _recorded_ids(source, "ownerPeerIds")
            )
            for source in active_sources(context)
        )

    def live_worker_sources(worker: Mapping[str, object]) -> list[Mapping[str, object]]:
        return [
            source
            for source in _worker_sources(worker)
            if _recorded_ids(source, "cloneIds") <= live_clone_ids
        ]

    def has_replacement_clone(worker: Mapping[str, object]) -> bool:
        return any(
            _call_count(source, "id") not in before_source_ids
            and source.get("kind") == "local"
            and replacement_track_id in _recorded_ids(source, "trackIds")
            for source in live_worker_sources(worker)
        )

    def renders_for(context: Mapping[str, object], worker: Mapping[str, object]) -> bool:
        """A native-marked render context whose local sources are the worker's clone."""
        worker_clone_ids = {
            clone_id
            for source in live_worker_sources(worker)
            for clone_id in _recorded_ids(source, "cloneIds")
        }
        local = [
            source for source in active_sources(context) if source.get("kind") == "local"
        ]
        supplied_source_ids = {
            source_id
            for source in live_worker_sources(worker)
            if source.get("renderContextId") == context["id"]
            for source_id in _recorded_ids(source, "renderSourceIds")
        }
        return (
            bool(local)
            and all(
                None not in cast("list[object]", source["cloneIds"])
                and _recorded_ids(source, "cloneIds")
                and _recorded_ids(source, "cloneIds") <= worker_clone_ids
                and _call_count(source, "id") in supplied_source_ids
                for source in local
            )
            and has_replacement_source(context, kind="local", target="worklet")
        )

    def source_belongs_to_replacement(source: Mapping[str, object]) -> bool:
        if source.get("kind") == "local":
            return replacement_track_id in _recorded_ids(source, "trackIds")
        if source.get("kind") == "remote":
            return replacement_peer_id in _recorded_ids(source, "ownerPeerIds")
        return False

    old_source_contexts = [
        context
        for context in old["contexts"]
        if any(
            _call_count(source, "id") in before_source_ids
            for source in _source_records(context)
        )
    ]
    old_source_workers = [
        worker for worker in old["workers"] if _worker_sources(worker)
    ]
    capture_clone_ids = {
        clone_id
        for worker in capture_workers
        for source in live_worker_sources(worker)
        for clone_id in _recorded_ids(source, "cloneIds")
    }
    replacement_generator_ids = {
        generator_id
        for context in roles["capture"]
        for source in active_sources(context)
        if _call_count(source, "id") not in before_source_ids
        and source.get("kind") == "local"
        and source_belongs_to_replacement(source)
        for generator_id in _recorded_ids(source, "generatorIds")
    }
    checks = _base_checks(before, snapshot, capture_kind=capture_kind)
    checks.update(
        {
            "old_peer_identities_preserved": len(old["peers"])
            == len(before_ids["peers"]),
            "old_channel_identities_preserved": len(old["channels"])
            == len(before_ids["channels"]),
            "old_track_identities_preserved": len(old["tracks"])
            == len(before_ids["tracks"]),
            "old_peers_terminal_once": all(
                _terminally_released(
                    peer, release_key="closeCalls", terminal_state="closed"
                )
                for peer in old["peers"]
            ),
            "old_channels_terminal_once": all(
                _terminally_released(
                    channel, release_key="closeCalls", terminal_state="closed"
                )
                for channel in old["channels"]
            ),
            "old_tracks_terminal_once": all(
                _terminally_released(
                    track, release_key="stopCalls", terminal_state="ended"
                )
                for track in old["tracks"]
            ),
            "old_generators_terminal_once": len(old_generators) == len(old_generator_ids)
            and all(
                _terminally_released(
                    generator, release_key="stopCalls", terminal_state="ended"
                )
                for generator in old_generators
            ),
            "other_generators_terminal_once": all(
                _call_count(generator, "id") in replacement_generator_ids
                or _terminally_released(
                    generator, release_key="stopCalls", terminal_state="ended"
                )
                for generator in generators
            ),
            "one_live_replacement_peer": len(live_peers) == 1,
            "one_live_replacement_channel": len(live_channels) == 1,
            "one_live_replacement_track": len(live_tracks) == 1,
            "replacement_channel_owned_by_peer": len(live_channels) == 1
            and live_channels[0].get("ownerPeerId") == replacement_peer_id,
            "replacement_sender_matches_input_policy": len(live_peers) == 1
            and snapshot.get("pushToTalk") is not None
            and live_peers[0].get("senderTrackId")
            == (None if snapshot.get("pushToTalk") is True else replacement_track_id),
            "other_new_peers_terminal_once": all(
                peer in live_peers
                or _terminally_released(
                    peer, release_key="closeCalls", terminal_state="closed"
                )
                for peer in new["peers"]
            ),
            "other_new_channels_terminal_once": all(
                channel in live_channels
                or _terminally_released(
                    channel, release_key="closeCalls", terminal_state="closed"
                )
                for channel in new["channels"]
            ),
            "other_new_tracks_terminal_once": all(
                track in live_tracks
                or _terminally_released(
                    track, release_key="stopCalls", terminal_state="ended"
                )
                for track in new["tracks"]
            ),
            "live_source_edges_owned_by_replacement": all(
                source_belongs_to_replacement(source)
                for context in live_contexts
                for source in active_sources(context)
            )
            and all(
                source_belongs_to_replacement(source)
                for worker in live_workers
                for source in live_worker_sources(worker)
            ),
            "closed_contexts_terminal_once": all(
                context in live_contexts
                or _context_released(context, require_terminal=True)
                for context in current["contexts"]
            ),
        }
    )
    if capture_kind == "mstp":
        checks.update(
            {
                "old_source_producer_witness": bool(old_source_workers),
                "old_source_contexts_terminal_once": all(
                    _context_released(context, require_terminal=True)
                    for context in old_source_contexts
                ),
                "old_source_producers_terminal_once": bool(old_source_workers)
                and all(
                    _call_count(worker, "terminateCalls") == 1
                    for worker in old_source_workers
                ),
                "old_clones_terminal_once": bool(old["clones"])
                and all(
                    _terminally_released(
                        clone, release_key="stopCalls", terminal_state="ended"
                    )
                    for clone in old["clones"]
                ),
                "one_live_capture_edge": len(capture_workers) == 1
                and has_replacement_clone(capture_workers[0])
                and (
                    not roles["capture"]
                    or (
                        len(roles["capture"]) == 1
                        and renders_for(roles["capture"][0], capture_workers[0])
                    )
                ),
                "closed_workers_terminal_once": all(
                    worker in live_workers or _call_count(worker, "terminateCalls") == 1
                    for worker in current["workers"]
                ),
                "other_clones_terminal_once": all(
                    _call_count(clone, "id") in capture_clone_ids
                    or _terminally_released(
                        clone, release_key="stopCalls", terminal_state="ended"
                    )
                    for clone in current["clones"]
                ),
            }
        )
    else:
        checks.update(
            {
                "old_source_context_witness": bool(old_source_contexts),
                "old_source_contexts_terminal_once": bool(old_source_contexts)
                and all(
                    _context_released(context, require_terminal=True)
                    for context in old_source_contexts
                ),
                "one_live_capture_edge": len(roles["capture"]) == 1
                and has_replacement_source(
                    roles["capture"][0], kind="local", target="worklet"
                ),
            }
        )
    payload = _gate_payload(
        checks,
        mechanism="conversation switch",
        before=before,
        snapshot=snapshot,
        require_terminal=True,
        require_replacement=True,
    )
    payload["roleIds"] = {
        role: [_call_count(context, "id") for context in contexts]
        for role, contexts in roles.items()
    }
    payload["liveSourceContextIds"] = [
        _call_count(context, "id")
        for context in live_contexts
        if active_sources(context)
    ]
    payload["oldSourceContextIds"] = [
        _call_count(context, "id") for context in old_source_contexts
    ]
    payload["captureWorkerIds"] = [
        _call_count(worker, "id") for worker in capture_workers
    ]
    payload["oldSourceWorkerIds"] = [
        _call_count(worker, "id") for worker in old_source_workers
    ]
    return payload


def _gate_payload(
    checks: Mapping[str, bool],
    *,
    mechanism: str,
    before: Mapping[str, object],
    snapshot: Mapping[str, object],
    require_terminal: bool,
    require_replacement: bool,
) -> dict[str, object]:
    """Emit enough stable measurements to identify every failing conjunct."""
    expected: dict[str, object] = {
        "releaseCalls": 1,
        "terminalStateRequired": require_terminal,
        "duplicateListenerAdds": 0,
        "queueDepth": 0,
    }
    if require_replacement:
        expected.update({"replacementLiveEach": 1, "requiredRecorderEdges": 1})
    if require_terminal:
        expected["terminalStates"] = {
            "peer": "closed",
            "channel": "closed",
            "track": "ended",
            "context": "closed",
            "clone": "ended",
            "generator": "ended",
        }
    return {
        "ac": "AC-10.lifecycle-resources",
        "partialAssertions": "not_evaluated",
        "evaluated": True,
        "mechanism": mechanism,
        "expected": expected,
        "expectedByCheck": {name: True for name in checks},
        "checks": dict(checks),
        "measurements": {
            "before": {
                "peers": _resources(before, "peers"),
                "channels": _resources(before, "channels"),
                "tracks": _resources(before, "tracks"),
                "contexts": _resources(before, "contexts"),
                "workers": _resources(before, "workers"),
                "clones": _resources(before, "clones"),
                "generators": _resources(before, "generators"),
                "captureKind": before.get("captureKind"),
                "captureActive": before.get("captureActive"),
                "audioTurnOutbox": before.get("audioTurnOutbox"),
                "v62": before.get("v62"),
                "listenerAdds": before.get("listenerAdds"),
                "lifecycleListenerAdds": before.get("lifecycleListenerAdds"),
            },
            "after": {
                "peers": _resources(snapshot, "peers"),
                "channels": _resources(snapshot, "channels"),
                "tracks": _resources(snapshot, "tracks"),
                "contexts": _resources(snapshot, "contexts"),
                "workers": _resources(snapshot, "workers"),
                "clones": _resources(snapshot, "clones"),
                "generators": _resources(snapshot, "generators"),
                "captureActive": snapshot.get("captureActive"),
                "queuedAudioTurns": snapshot.get("queuedAudioTurns"),
                "audioTurnOutbox": snapshot.get("audioTurnOutbox"),
                "v62": snapshot.get("v62"),
                "v62DurablyQueued": snapshot.get("v62DurablyQueued"),
                "duplicateListenerAdds": snapshot.get("duplicateListenerAdds"),
                "listenerAdds": snapshot.get("listenerAdds"),
                "lifecycleListenerAdds": snapshot.get("lifecycleListenerAdds"),
            },
        },
        "passed": all(checks.values()),
    }


def _assert_gate(payload: Mapping[str, object]) -> None:
    """Print and enforce one fully attributed lifecycle gate."""
    print("GATE_ASSERTION " + json.dumps(payload), flush=True)
    checks = cast("Mapping[str, bool]", payload["checks"])
    failures = [name for name, passed in checks.items() if not passed]
    assert not failures, f"lifecycle resource checks failed: {failures}; {payload}"


def _fail_before_gate(stage: str, details: object) -> Never:
    """Emit an explicit non-evaluation before raising a setup failure."""
    payload = {
        "ac": "AC-10.lifecycle-resources",
        "partialAssertions": "not_evaluated",
        "evaluated": False,
        "stage": stage,
        "details": details,
    }
    print("GATE_ASSERTION " + json.dumps(payload), flush=True)
    raise AssertionError(f"lifecycle gate was not evaluated at {stage}: {details}")


def test_backgrounding_releases_the_recorder_audio_session_socket_and_pending_upload(
    page: Page, real_voice_server: str, browser_name: str
) -> None:
    _start_conversation(page, real_voice_server)
    _begin_held_recording(page, trusted=browser_name == "firefox")
    if browser_name == "firefox":
        _wait_for_live_render_edge(page)
    before = _snapshot(page)

    # A second page brought to the front is what backgrounding looks like to an
    # owner, and it is what this test used to do. It never worked: headless has
    # no window manager, so the displaced page stays `visible` on both engines
    # and the wait below ran to its timeout wherever it ran. `hide_page` stands
    # in for the window manager instead, and the app's listeners still get a
    # real `visibilitychange`.
    session, mechanism = hide_page(page)
    try:
        page.wait_for_function(
            "() => document.visibilityState === 'hidden'", timeout=10_000
        )
        try:
            page.wait_for_function(
                """() => {
                  const value = window.__voiceLifecycleSnapshot();
                  return value.peers.every((item) => item.closeCalls === 1)
                    && value.peers.every((item) => item.readyState === "closed")
                    && value.channels.every((item) => item.closeCalls === 1)
                    && value.channels.every((item) => item.readyState === "closed")
                    && value.tracks.every((item) => item.stopCalls === 1)
                    && value.tracks.every((item) => item.readyState === "ended")
                    && value.contexts.every((item) => item.closeCalls === 1)
                    && value.contexts.every((item) => item.readyState === "closed")
                    && value.contexts.every((item) => item.closeSettled === true)
                    && value.contexts.every((item) => item.closeRejected === false)
                    && value.workers.every((item) => item.terminateCalls === 1)
                    && value.clones.every((item) => item.stopCalls === 1)
                    && value.clones.every((item) => item.readyState === "ended")
                    && value.generators.every((item) => item.stopCalls === 1 && item.readyState === "ended")
                    && value.captureActive === false
                    && value.queuedAudioTurns === 0
                    && value.audioTurnOutbox === 0
                    && (value.v62 === null || (
                      value.v62.held.length === 0 && value.v62.pendingUploads.length === 0
                    ));
                }""",
                timeout=10_000,
            )
        except PlaywrightTimeoutError:
            pass  # the assertion below reports every unreleased real resource
        snapshot = _snapshot(page)
    finally:
        show_page(page, session)

    _assert_gate(
        _release_payload(
            before,
            snapshot,
            mechanism=f"background via {mechanism}",
            require_terminal=True,
            capture_kind=_expected_capture_kind(browser_name),
        )
    )


_OBSERVE_PAGEHIDE_RELEASE = """async () => {
  const started = performance.now();
  const deadline = started + 2000;
  window.dispatchEvent(new PageTransitionEvent('pagehide'));
  while (true) {
    const snapshot = window.__voiceLifecycleSnapshot();
    const observedAt = performance.now();
    const released = snapshot.workers.every(item => item.terminateCalls === 1)
      && snapshot.peers.every(item => item.readyState === "closed")
      && snapshot.channels.every(item => item.readyState === "closed")
      && snapshot.contexts.every(item => item.closeSettled === true)
      && snapshot.generators.every(item => item.stopCalls === 1 && item.readyState === "ended")
      && (snapshot.v62 === null || (snapshot.v62.held.length === 0 && snapshot.v62.pendingUploads.length === 0));
    if (released || observedAt >= deadline) return {
      withinDeadline: released && observedAt <= deadline, elapsedMs: observedAt - started, snapshot,
    };
    await new Promise(resolve => setTimeout(resolve, Math.min(10, deadline - observedAt)));
  }
}"""


def test_unmounting_releases_the_recorder_audio_session_socket_and_pending_upload(
    page: Page, real_voice_server: str, browser_name: str
) -> None:
    _start_conversation(page, real_voice_server)
    _begin_held_recording(page, trusted=browser_name == "firefox")
    if browser_name == "firefox":
        _wait_for_live_render_edge(page)
    before = _snapshot(page)

    observed = cast("dict[str, object]", page.evaluate(_OBSERVE_PAGEHIDE_RELEASE))
    print("PAGEHIDE_DEADLINE " + json.dumps(observed), flush=True)
    assert observed["withinDeadline"] is True, observed
    _assert_gate(
        _release_payload(
            before,
            cast("Mapping[str, object]", observed["snapshot"]),
            mechanism="pagehide with observable teardown",
            require_terminal=True,
            capture_kind=_expected_capture_kind(browser_name),
        )
    )
    page.goto(f"{real_voice_server}/health")
    persisted_raw = page.evaluate("window.name")
    if not isinstance(persisted_raw, str):
        _fail_before_gate("pagehide snapshot type", repr(persisted_raw))
    try:
        parsed: object = json.loads(persisted_raw)
    except json.JSONDecodeError as error:
        _fail_before_gate("pagehide snapshot parse", str(error))
    if not isinstance(parsed, dict):
        _fail_before_gate("pagehide snapshot shape", repr(parsed))
    persisted = cast("dict[str, object]", parsed)
    snapshot_raw = persisted.get("therapyLifecycle")
    if not isinstance(snapshot_raw, dict):
        _fail_before_gate("pagehide lifecycle shape", repr(snapshot_raw))
    snapshot = cast("Mapping[str, object]", snapshot_raw)
    # A turn still pending in v62's ledger when the page went is not orphaned if it
    # is durably queued with a resend path (spec AC-10): read from this origin's
    # capture database once the page is gone.
    snapshot = {**snapshot, "v62DurablyQueued": _v62_durably_queued(page)}

    _assert_gate(
        _release_payload(
            before,
            snapshot,
            mechanism="pagehide navigation",
            require_terminal=False,
            capture_kind=_expected_capture_kind(browser_name),
        )
    )


def test_navigating_during_a_sounded_hold_releases_resources_and_keeps_its_audio(
    page: Page, real_voice_server: str, browser_name: str, firefox_lifecycle_logs: Path,
) -> None:
    firefox = browser_name == "firefox"
    log_offsets = {
        path: path.stat().st_size for path in firefox_lifecycle_logs.glob("gecko*.moz_log")
    } if firefox else {}
    keep_alive = _FIREFOX_SOUNDED_KEEP_ALIVE if browser_name == "firefox" else MIC_KEEP_ALIVE_JS
    _start_conversation(
        page,
        real_voice_server,
        microphone_probe=keep_alive + _REAL_AUDIO_AND_WIRE_PROBE + _SOUNDED_HOLD_PROBE,
    )
    if browser_name == "firefox":
        _prime_sounded_capture(page)
    _begin_held_recording(page, trusted=True)
    held = cast("list[str]", page.evaluate("() => window.__v62CaptureProbe.held()"))
    assert len(held) == 1, held
    turn_id = held[0]
    wav = Path(__file__).resolve().parents[2] / "data/audio/one_sentence_16k.wav"
    clip = base64.b64encode(wav.read_bytes()).decode()
    try:
        wait_for_async_predicate(
            page, _WAIT_FOR_SOUNDED_CHECKPOINT, [turn_id, clip], timeout=5_000
        )
    finally:
        sounded = page.evaluate("() => window.__soundedHold")
        print(
            "SOUNDED_HOLD " + json.dumps({"turn_id": turn_id, "probe": sounded}),
            flush=True,
        )
    with page.expect_popup() as popup:
        page.evaluate("url => window.open(url, 'voice-resource-observer')", f"{real_voice_server}/health")
    observer = popup.value
    try:
        if browser_name == "firefox":
            observer.evaluate("""() => {
              window.__departingJson = JSON.stringify({therapyLifecycle: opener.__voiceLifecycleSnapshot()});
              opener.__voiceLifecyclePublish = serialized => { window.__departingJson = serialized; };
              window.__departingSnapshot = () => JSON.parse(window.__departingJson).therapyLifecycle;
              window.__departingCloseReceipts = {};
              opener.__voiceLifecycleObserveClose = (id, promise) => {
                void promise.then(
                  () => { window.__departingCloseReceipts[id] = {fulfilled: true}; },
                  error => {
                    window.__departingCloseReceipts[id] = {
                      name: error.name, message: error.message,
                    };
                  },
                );
              };
            }""")
        else:
            observer.evaluate("() => { window.__departingSnapshot = opener.__voiceLifecycleSnapshot; }")
        before = _snapshot(page)
        assert cast("Mapping[str, object]", before["v62"])["held"] == [turn_id], before
        assert any(worker["terminateCalls"] == 0 for worker in _resources(before, "workers")), before
        assert all(_recorder_witnesses(before, capture_kind=str(before["captureKind"])).values()), before
        alive = [worker for worker in page.workers if "mic-capture-worker.js" in worker.url]
        assert alive, before
        closures: dict[int, list[float]] = {id(worker): [] for worker in alive}

        def worker_closed(worker: Worker) -> None:
            closures[id(worker)].append(time.monotonic())

        for worker in alive:
            worker.on("close", worker_closed)
        started = time.monotonic()
        observer.evaluate("() => { window.__navigationStarted = performance.now(); }")
        page.goto(f"{real_voice_server}/health", wait_until="commit")
        observed = cast("dict[str, object]", observer.evaluate("""async (firefox) => {
          const deadline = window.__navigationStarted + 2000;
          const observedContextClose = item => {
            if (item.readyState === 'closed' && (item.fixtureOwned === true
              || item.closeCalls === 1 && item.closeSettled === true && item.closeRejected === false)) return true;
            const receipt = window.__departingCloseReceipts?.[item.id];
            return firefox && item.closeCalls === 1 && item.closeRejected === false
              && (receipt?.fulfilled === true || receipt?.name === 'InvalidStateError'
                && receipt.message === 'Navigated away from page');
          };
          while (true) {
            const snapshot = window.__departingSnapshot();
            const now = performance.now();
            const released = snapshot.workers.every(item => item.terminateCalls === 1)
              && snapshot.peers.every(item => item.closeCalls === 1 && item.readyState === 'closed')
              && snapshot.channels.every(item => item.closeCalls === 1
                && (item.readyState === 'closed' || firefox && item.readyState === 'closing'))
              && snapshot.tracks.every(item => item.stopCalls === 1 && item.readyState === 'ended')
              && snapshot.clones.every(item => item.stopCalls === 1 && item.readyState === 'ended')
              && snapshot.generators.every(item => item.stopCalls === 1 && item.readyState === 'ended')
              && snapshot.contexts.every(observedContextClose);
            if (released || now >= deadline) return {
              snapshot, withinDeadline: released && now <= deadline,
              elapsedMs: now - window.__navigationStarted,
              closeReceipts: window.__departingCloseReceipts,
            };
            await new Promise(resolve => setTimeout(resolve, Math.min(10, deadline - now)));
          }
        }""", firefox))
        if firefox:
            observed["native"] = _observe_firefox_native_release(
                firefox_lifecycle_logs, log_offsets, started + 2,
            )
        durable = _v62_durably_queued(page)
        closure_times = [[(at - started) * 1000 for at in values] for values in closures.values()]
        evidence = {"ac": "AC-10.live-navigation", "turn_id": turn_id, "before": before,
                    "after": observed, "workerCloseMs": closure_times, "resendableIds": durable}
        print("GATE_ASSERTION " + json.dumps(evidence), flush=True)
        assert observed["withinDeadline"] is True, evidence
        if firefox:
            assert cast("Mapping[str, object]", observed["native"])["withinDeadline"] is True, evidence
        assert all(len(values) == 1 for values in closure_times), evidence
        assert all(values[0] <= 2_000 for values in closure_times), evidence
        assert turn_id in durable, evidence
        assert cast("Mapping[str, object]", observed["snapshot"])["duplicateListenerAdds"] == 0, evidence
    finally:
        observer.close()


def test_switching_conversations_releases_old_voice_resources_without_leaks(
    page: Page, real_voice_server: str, browser_name: str
) -> None:
    capture_kind = _expected_capture_kind(browser_name)
    _start_conversation(page, real_voice_server)
    _begin_held_recording(page, trusted=browser_name == "firefox")
    if browser_name == "firefox":
        _wait_for_live_render_edge(page)
    before = _snapshot(page)
    before_ids = {
        key: [_call_count(resource, "id") for resource in _resources(before, key)]
        for key in ("peers", "channels", "tracks", "contexts")
    }
    before_ids["sources"] = [
        _call_count(source, "id")
        for context in _resources(before, "contexts")
        for source in _source_records(context)
    ] + [
        _call_count(source, "id")
        for worker in _resources(before, "workers")
        for source in _worker_sources(worker)
    ]

    original_peer = page.evaluate("() => peerConnectionId")
    if browser_name == "firefox":
        page.locator("#history").press("Enter")
    else:
        page.locator("#history").click()
    with page.expect_response("**/api/voice/disconnect?pc_id=*") as response:
        if browser_name == "firefox":
            page.locator("#session-new").press("Enter")
        else:
            page.locator("#session-new").click()
    if not response.value.ok:
        _fail_before_gate(
            "disconnect response",
            {"status": response.value.status, "body": response.value.text()},
        )
    page.wait_for_function(
        """oldPeer => peerConnectionId && peerConnectionId !== oldPeer
          && document.getElementById("status").textContent === "listening" """,
        arg=original_peer,
        timeout=_CONNECT_CEILING_MS,
    )
    assert page.evaluate("() => startVoiceInput()") is True
    try:
        page.wait_for_function(
            """([before, kind]) => {
          const snap = window.__voiceLifecycleSnapshot();
          if (!snap || !snap.peers || !snap.channels || !snap.tracks || !snap.contexts) {
            return false;
          }
          if (document.querySelector("#status")?.textContent !== "listening") return false;
          const old = (kind, item) => before[kind].includes(item.id);
          const livePeers = snap.peers.filter((item) =>
            !old("peers", item) && item.closeCalls === 0 && item.readyState === "connected");
          const liveChannels = snap.channels.filter((item) =>
            !old("channels", item) && item.closeCalls === 0 && item.readyState === "open");
          const liveTracks = snap.tracks.filter((item) =>
            !old("tracks", item) && item.stopCalls === 0 && item.readyState === "live");
          if (livePeers.length !== 1 || liveChannels.length !== 1 || liveTracks.length !== 1) {
            return false;
          }
          const peer = livePeers[0];
          const channel = liveChannels[0];
          const track = liveTracks[0];
          const liveClone = (id) => snap.clones.some((clone) =>
            clone.id === id && clone.stopCalls === 0 && clone.readyState === "live");
          const captureProducers = snap.workers.filter((worker) =>
            worker.terminateCalls === 0
            && worker.sources.some((source) =>
              !before.sources.includes(source.id)
              && source.kind === "local"
              && source.trackIds.includes(track.id)
              && source.cloneIds.every(liveClone)));
          const captureContexts = snap.contexts.filter((context) =>
            context.closeCalls === 0 && context.worklets.length > 0
            && context.sources.some((source) =>
              !before.sources.includes(source.id)
              && source.disconnectCalls === 0
              && source.kind === "local"
              && source.trackIds.includes(track.id)
              && source.connectTargets.includes("worklet")));
          const recorders = kind === "mstp" ? captureProducers : captureContexts;
          // Push-to-talk keeps the sender trackless (0b229df); hands-free routes the track.
          const senderTrackId = snap.pushToTalk === true ? null : track.id;
          return channel.ownerPeerId === peer.id
            && snap.pushToTalk !== null
            && peer.senderTrackId === senderTrackId
            && recorders.length === 1;
        }""",
            arg=[before_ids, capture_kind],
            timeout=_CONNECT_CEILING_MS,
        )
    except PlaywrightTimeoutError:
        _fail_before_gate("replacement ownership chain", _snapshot(page))
    try:
        page.wait_for_function(
            """() => window.__voiceLifecycleSnapshot().contexts
              .filter((context) => context.closeCalls > 0)
              .every((context) => context.readyState === "closed"
                && context.closeSettled === true
                && context.closeRejected === false)""",
            timeout=10_000,
        )
    except PlaywrightTimeoutError:
        pass  # the emitted gate identifies every unsettled context
    snapshot = _snapshot(page)

    _assert_gate(_switch_payload(before, snapshot, capture_kind=capture_kind))
