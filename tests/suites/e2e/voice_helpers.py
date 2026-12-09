"""Shared real-voice e2e drivers — open a blank conversation, speak, read the wire.

Extracted from `test_every_utterance_receives_exactly_one_assistant_reply.py`
so no test imports another test module for its helpers. The injected
microphone mechanism lives here once: the JS probe, the loop-aligned fix, and
all helpers that speak through it.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.utils.deadline import fail_after
from tests.utils.mic_keep_alive import MIC_KEEP_ALIVE_JS, assert_mic_keep_alive_is_exact
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.type_contracts import PointerDispatcher

SPOKEN_WAV = Path(__file__).resolve().parents[2] / "data" / "audio" / "one_sentence_16k.wav"
SPOKEN_PHRASES = ("long day", "talk about it")
UTTERANCE_COUNT = 2
CONNECT_CEILING_MS = 60_000
GESTURE_CEILING_MS = 5_000
TURN_CEILING_MS = 120_000

#: The capture-v62 client's gestures and live microphone PCM, from its capture worker.
#:
#: v62's dock hands each gesture to the worker's ledger instead of dispatching
#: `therapy:voice-*`, and the worker reads the microphone itself, so a press is
#: seen where it reaches capture: the inputs as the page posts them to the worker,
#: and the PCM inside the worker as its reader receives it. Each record goes to
#: every function in `window.__v62CaptureListeners`, in the shape the v61 events
#: had: `{kind: "start", mode}` once a gesture is both promoted by the dock and
#: armed by the worker's ledger, `{kind: "end", cancelled, lifecycle}` when a
#: started gesture is released, cancelled or interrupted, `{kind: "draft"}` when
#: the dock ends it as a draft (no publication, so never a release), and `{kind: "pcm", pcm, rate}` per batch read when the page set
#: `window.__v62CaptureObservePcm` before the worker was built (without it the
#: worker is built untouched). A v61 page builds no v62 worker, so on it this
#: records nothing.
V62_CAPTURE_PROBE = """
(() => {
  if (window.__v62CaptureProbe) return;
  const listeners = window.__v62CaptureListeners ||= [];
  const probe = window.__v62CaptureProbe = {workers: 0, listenerErrors: [], workerErrors: []};
  // Ledger turns by id: armed by the worker, then one terminal effect
  // (`capture-core.js` `advance`), and the started gestures still held.
  const turns = new Map();
  const held = new Set();
  const started = new Set();
  const TERMINAL = ["sealed", "draft", "discarded", "overlap", "not-recorded", "refused"];
  probe.held = () => [...held];
  probe.started = () => [...started];
  probe.ledgerPending = () => [...turns].filter(([, turn]) => turn.armed && !turn.terminal)
    .map(([id]) => id);
  const emit = (record) => {
    for (const listener of listeners) {
      try { listener(record); } catch (error) {
        if (probe.listenerErrors.length < 20) probe.listenerErrors.push(String(error));
      }
    }
  };
  const WORKER_OBSERVER = [
    "const portHandler = Object.getOwnPropertyDescriptor(MessagePort.prototype, 'onmessage');",
    "let scope = self;",
    "while (!Object.getOwnPropertyDescriptor(scope, 'onmessage')) scope = Object.getPrototypeOf(scope);",
    "const scopeHandler = Object.getOwnPropertyDescriptor(scope, 'onmessage');",
    "import {PcmResampler} from PCM_MODULE_URL;",
    "const converters = new Map();",
    "const report = (rate, raw, source) => {",
    "  let converter = converters.get(source);",
    "  if (!converter || converter.inputRate !== rate) converters.set(source, converter = new PcmResampler(rate));",
    "  const pcm = converter.push(raw);",
    "  if (pcm.length) self.postMessage({type: 'probe-live-pcm', rate: 16000, pcm, source}, [pcm.buffer]);",
    "};",
    "const failed = (error) => self.postMessage({type: 'probe-live-pcm-error', error: String(error)});",
    "const observeReadable = (readable, source) => {",
    "  const getReader = readable.getReader;",
    "  readable.getReader = function (...args) {",
    "    const reader = getReader.apply(this, args);",
    "    const read = reader.read.bind(reader);",
    "    reader.read = () => read().then((result) => {",
    "      try {",
    "        const frame = result.value;",
    "        if (!result.done && frame) {",
    "          const channel = new Float32Array(frame.numberOfFrames);",
    "          frame.copyTo(channel, {planeIndex: 0, format: 'f32-planar'});",
    "          const pcm = new Int16Array(channel.length);",
    "          for (let i = 0; i < channel.length; i += 1) {",
    "            const sample = Math.max(-1, Math.min(1, channel[i]));",
    "            pcm[i] = sample < 0 ? sample * 32768 : sample * 32767;",
    "          }",
    "          report(frame.sampleRate, pcm, source);",
    "        }",
    "      } catch (error) { failed(error); }",
    "      return result;",
    "    });",
    "    return reader;",
    "  };",
    "};",
    "const observePort = (port, rate, source) => {",
    "  Object.defineProperty(port, 'onmessage', {configurable: true,",
    "    get() { return portHandler.get.call(port); },",
    "    set(handler) {",
    "      portHandler.set.call(port, handler && ((event) => {",
    "        const data = event.data;",
    "        if (data && data.type === 'render-batch') {",
    "          try { report(rate, data.pcm.slice(0, data.samples), source); } catch (error) { failed(error); }",
    "        }",
    "        return handler.call(port, event);",
    "      }));",
    "    }});",
    "};",
    "Object.defineProperty(self, 'onmessage', {configurable: true,",
    "  get() { return scopeHandler.get.call(self); },",
    "  set(handler) {",
    "    scopeHandler.set.call(self, handler && ((event) => {",
    "      const data = event.data;",
    "      if (data && data.type === 'attach') {",
    "        if (data.port instanceof MessagePort) observePort(data.port, data.rate, data.source);",
    "        else if (data.readable) observeReadable(data.readable, data.source);",
    "      }",
    "      return handler.call(self, event);",
    "    }));",
    "  }});",
  ].join("\\n");
  const moduleUrl = (source) => URL.createObjectURL(
    new Blob([source], {type: "text/javascript"}),
  );
  // A gesture starts once the dock promoted it and the ledger armed it (opened its
  // turn); only a started gesture ends. The worker reads the microphone whether or
  // not anything is pressed, so its PCM alone says nothing about a press.
  window.Worker = new Proxy(window.Worker, {
    construct(target, args) {
      if (!String(args[0] ?? "").includes("/capture-v62/mic-capture-worker.js")) {
        return Reflect.construct(target, args, target);
      }
  const gestures = new Map();
  const gesture = (id) => {
    if (!gestures.has(id)) gestures.set(id, {mode: null, armed: false, started: false, end: null});
    return gestures.get(id);
  };
  const startIfReady = (id, at) => {
    const entry = gesture(id);
    if (entry.started || !entry.armed || entry.mode === null) return;
    entry.started = true;
    held.add(id);
    started.add(id);
    emit({kind: "start", mode: entry.mode, id, at});
    if (entry.end) finish(id, entry.end);
  };
  const finish = (id, end) => {
    gestures.delete(id);
    held.delete(id);
    emit({kind: "end", ...end, id});
  };
      let url = args[0];
      if (window.__v62CaptureObservePcm === true) {
        const real = new URL(String(args[0]), location.href).href;
        url = moduleUrl("import " + JSON.stringify(moduleUrl(WORKER_OBSERVER.replace("PCM_MODULE_URL",
          JSON.stringify(new URL("/capture-v61/mic-capture-pcm.js", location.href).href))))
          + ";\\nimport " + JSON.stringify(real) + ";\\n");
      }
      const worker = Reflect.construct(target, [url, ...args.slice(1)], target);
      const workerId = ++probe.workers;
      const trace = (direction, event) => {
        probe.holdTrace?.push({
          at: performance.now(), direction, worker: workerId, type: event.type,
          id: event.id, ids: event.ids, mode: event.mode, granted: event.granted,
          reason: event.reason, replayed: event.replayed,
        });
      };
      const post = worker.postMessage.bind(worker);
      worker.postMessage = (message, ...rest) => {
        const at = performance.now();
        const type = message?.type;
        if (probe.holdTrace && ["arm", "promote", "policy", "release", "cancel", "draft",
          "interrupt"].includes(type)) trace("input", message);
        if (type === "promote" && gesture(message.id).mode === null) {
          gesture(message.id).mode = message.mode ?? "unknown";
          startIfReady(message.id, at);
        } else if (["release", "cancel", "draft"].includes(type) && gestures.has(message.id)) {
          const entry = gestures.get(message.id);
          const end = type === "draft"
            ? {kind: "draft", at}
            : {cancelled: type === "cancel", lifecycle: false, at};
          if (entry.started) finish(message.id, end);
          else if (entry.mode !== null) entry.end = end;
          else gestures.delete(message.id);
        } else if (type === "interrupt") {
          for (const [id, entry] of [...gestures]) {
            if (entry.started) finish(id, {cancelled: false, lifecycle: true, at});
            else gestures.delete(id);
          }
        }
        return post(message, ...rest);
      };
      let transfer = null;
      const terminal = (effect) => {
        if (probe.holdTrace && TERMINAL.includes(effect?.type)) trace("effect", effect);
        for (const id of effect && TERMINAL.includes(effect.type) ? effect.ids ?? [effect.id] : []) {
          const turn = turns.get(id);
          if (turn?.worker === workerId && !turn.terminal) turn.terminal = effect.type;
        }
      };
      worker.addEventListener("message", ({data}) => {
        try {
          if (data?.type === "effect-start") {
            if (transfer) throw new Error("overlapping capture transfer");
            const effect = data.effect;
            const spans = [];
            const visit = span => {
              if (!Number.isSafeInteger(span?.length) || span.length < 0) throw new Error("invalid PCM manifest");
              spans.push({length: span.length, received: 0});
            };
            // Match mapEffectPcm: raw and parts require a descriptor even when it is missing.
            if (effect.pcm) visit(effect.pcm);
            if (effect.raw) visit(effect.raw.pcm);
            if (effect.parts) effect.parts.forEach(part => visit(part.pcm));
            transfer = {id: data.id, effect, spans};
          } else if (data?.type === "pcm" && transfer?.id === data.id) {
            const span = transfer.spans[data.part];
            if (!span || data.offset !== span.received || !(data.pcm instanceof Int16Array)
              || !data.pcm.length || data.pcm.length > 32768
              || span.received + data.pcm.length > span.length) throw new Error("invalid capture PCM packet");
            span.received += data.pcm.length;
          } else if (data?.type === "effect-end" && transfer?.id === data.id) {
            if (transfer.spans.some(span => span.received !== span.length)) throw new Error("incomplete capture transfer");
            terminal(transfer.effect);
            transfer = null;
          } else if (data?.type === "effect") {
            terminal(data.effect);
          }
          const effect = data?.type === "effect" ? data.effect : null;
          if (effect?.type === "armed") {
            trace("effect", effect);
            turns.set(effect.id, {worker: workerId, armed: true, terminal: null});
            gesture(effect.id).armed = true;
            startIfReady(effect.id, performance.now());
          } else if (data?.type === "probe-live-pcm") {
            emit({kind: "pcm", pcm: data.pcm, rate: data.rate, source: data.source,
              worker: workerId, at: performance.now()});
          } else if (data?.type === "probe-live-pcm-error") {
            throw new Error(data.error);
          }
        } catch (error) {
          if (probe.workerErrors.length < 20) probe.workerErrors.push(String(error));
        }
      });
      return worker;
    },
  });
})();
"""


@contextmanager
def trusted_mic_press(page: Page) -> Generator[None]:
    """Press the live halo and collect the pointer and worker trace for the hold."""
    page.evaluate(
        """() => {
          const probe = window.__v62CaptureProbe;
          const controller = new AbortController();
          probe.holdTrace = [];
          probe.holdTraceController = controller;
          const observe = event => {
            probe.holdTrace.push({
              at: performance.now(), type: event.type, pointerId: event.pointerId,
              isTrusted: event.isTrusted, isPrimary: event.isPrimary, button: event.button,
              onMic: document.getElementById("mic")?.contains(event.target) === true,
            });
          };
          for (const type of ["pointerdown", "pointerup", "pointercancel"]) {
            document.addEventListener(type, observe, {capture: true, signal: controller.signal});
          }
        }"""
    )
    try:
        page.locator("#mic").hover(timeout=10_000)
        page.mouse.down()
        delivered = page.evaluate(
            """() => window.__v62CaptureProbe.holdTrace.some(event =>
              event.type === "pointerdown" && event.onMic && event.isTrusted
                && event.isPrimary && event.button === 0)"""
        )
        assert delivered is True, "a trusted primary pointerdown did not reach the microphone halo"
        yield
    finally:
        try:
            trace = page.evaluate(
                """() => {
                  const probe = window.__v62CaptureProbe;
                  probe.holdTraceController.abort();
                  delete probe.holdTraceController;
                  const events = probe.holdTrace;
                  probe.holdTrace = null;
                  return {events, listenerErrors: probe.listenerErrors, workerErrors: probe.workerErrors};
                }"""
            )
            print("TRUSTED_MIC_HOLD " + json.dumps(trace), flush=True)
        except PlaywrightError as error:
            print(f"TRUSTED_MIC_HOLD trace unavailable: {error}", flush=True)


def assert_v62_capture_probe_clean(page: Page) -> None:
    """Fail if `V62_CAPTURE_PROBE` lost a record: a listener threw, or its worker shim did."""
    errors = page.evaluate(
        """() => {
          const probe = window.__v62CaptureProbe;
          return probe ? {listener: probe.listenerErrors, worker: probe.workerErrors} : null;
        }"""
    )
    assert not errors or (not errors["listener"] and not errors["worker"]), (
        f"the v62 capture probe failed, so its records are incomplete: {errors}"
    )


REAL_AUDIO_AND_WIRE_PROBE = """
(() => {
  window.__voiceReceived = [];
  window.__voiceSent = [];
  window.__voiceGestures = [];
  window.__voiceVisibilityEvents = [];
  window.__voiceUiObservation = {
    mutationRecords: 0,
    heartbeatRecords: 0,
    assistantAdditions: [],
  };

  const seenAssistantNodes = new WeakSet();
  const uiObserver = new MutationObserver((records) => {
    const observation = window.__voiceUiObservation;
    observation.mutationRecords += records.length;
    observation.heartbeatRecords += records.filter(
      (record) => record.type === "attributes"
        && record.attributeName === "data-voice-observer-heartbeat"
    ).length;
    for (const node of document.querySelectorAll(".msg.assistant")) {
      if (seenAssistantNodes.has(node)) continue;
      seenAssistantNodes.add(node);
      observation.assistantAdditions.push(
        node.dataset.transcript || node.textContent || ""
      );
    }
  });
  uiObserver.observe(document, {
    attributes: true,
    childList: true,
    subtree: true,
  });

  document.addEventListener("therapy:voice-start", () => {
    window.__voiceGestures.push({type: "start", at: performance.now()});
  });
  document.addEventListener("therapy:voice-end", (event) => {
    window.__voiceGestures.push({
      type: "end",
      at: performance.now(),
      cancelled: Boolean(event.detail?.cancelled),
    });
  });
  (window.__v62CaptureListeners ||= []).push((record) => {
    if (record.kind === "start") {
      window.__voiceGestures.push({type: "start", at: record.at});
    } else if (record.kind === "end") {
      window.__voiceGestures.push({type: "end", at: record.at, cancelled: record.cancelled});
    }
  });
  document.addEventListener("visibilitychange", () => {
    window.__voiceVisibilityEvents.push({
      hidden: document.hidden,
      state: document.visibilityState,
      at: performance.now(),
    });
  });

  const createDataChannel = RTCPeerConnection.prototype.createDataChannel;
  RTCPeerConnection.prototype.createDataChannel = function (...args) {
    const channel = createDataChannel.apply(this, args);
    const send = channel.send.bind(channel);
    channel.send = (data) => {
      try {
        window.__voiceSent.push({
          ...JSON.parse(data),
          __observedAt: performance.now(),
        });
      } catch (error) {}
      return send(data);
    };
    channel.addEventListener("message", (event) => {
      try {
        window.__voiceReceived.push({
          ...JSON.parse(event.data),
          __observedAt: performance.now(),
        });
      } catch (error) {}
    });
    return channel;
  };

  const micIsLive = (destination) => (
    destination?.stream?.getAudioTracks()[0]?.readyState === "live"
  );

  const audioSource = () => {
    const context = window.__voiceAudioContext ||= new AudioContext();
    if (!micIsLive(window.__voiceAudioDestination)) {
      window.__voiceAudioDestination = context.createMediaStreamDestination();
      window.__keepMicAlive(context, window.__voiceAudioDestination);
      window.__voiceMicRemints = (window.__voiceMicRemints || 0) + 1;
      console.info(
        `[voice-fixture] reminted #${window.__voiceMicRemints},`,
        `track ${window.__voiceAudioDestination.stream.getAudioTracks()[0]?.id}`,
      );
    }
    return {context, destination: window.__voiceAudioDestination};
  };

  window.__prepareVoiceFixture = () => { audioSource(); };

  const stopTrack = MediaStreamTrack.prototype.stop;
  MediaStreamTrack.prototype.stop = function (...args) {
    if (this.kind === "audio") {
      window.__voiceMicStops = (window.__voiceMicStops || 0) + 1;
    }
    console.warn(
      `[voice-fixture] stop() on ${this.kind} track, was ${this.readyState}`,
      new Error("stopped from").stack,
    );
    return stopTrack.apply(this, args);
  };

  navigator.mediaDevices.getUserMedia = async () => {
    const stream = audioSource().destination.stream;
    window.__voiceMicHandouts = (window.__voiceMicHandouts || 0) + 1;
    const track = stream.getAudioTracks()[0];
    console.info(
      `[voice-fixture] handout #${window.__voiceMicHandouts},`,
      `track ${track?.id} is ${track?.readyState}`,
    );
    return stream;
  };

  window.__playVoiceFixture = async (encoded) => {
    const {context, destination} = audioSource();
    await context.resume();
    const bytes = Uint8Array.from(atob(encoded), (value) => value.charCodeAt(0));
    const buffer = await context.decodeAudioData(bytes.buffer);
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(destination);
    source.start();
    await new Promise((resolve) => { source.onended = resolve; });
  };
})();
"""


@dataclass(frozen=True, slots=True)
class ProcessIdentities:
    """One server's processes, by the `service.instance.id` each stamps its records."""

    main: str
    workers: frozenset[str]


def process_identities(server_log: Path) -> ProcessIdentities:
    """Who is who, from each process's own first records in a server's log."""
    main: set[str] = set()
    workers: set[str] = set()
    for line in server_log.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record: object = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        fields = cast("Mapping[str, object]", record)
        name, instance = fields.get("event.name"), fields.get("service.instance.id")
        if not isinstance(instance, str):
            continue
        if name == "app.starting":
            main.add(instance)
        elif name == "worker.warm":
            workers.add(instance)
    assert len(main) == 1, f"this log is not one server's: main={main!r}"
    assert workers, "no worker in this log said it was warm"
    return ProcessIdentities(main.pop(), frozenset(workers))


def open_empty_conversation(page: Page, server: str) -> None:
    """Open a blank real-voice conversation with deterministic PCM input."""
    assert SPOKEN_WAV.is_file(), f"the spoken fixture is missing: {SPOKEN_WAV}"
    # Script installation is a driver command before navigation, not a gesture.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "browser to install the voice probe"):
        page.add_init_script(
            MIC_KEEP_ALIVE_JS + REAL_AUDIO_AND_WIRE_PROBE + V62_CAPTURE_PROBE
        )
    page.goto(f"{server}/")
    history = page.locator("#history")
    # Use a command budget for this pre-gesture visibility snapshot.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "browser to read the history control"):
        history_visible = history.is_visible()
    if history_visible:
        history.click()
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text(
        "listening", timeout=CONNECT_CEILING_MS
    )
    # This checks the installed microphone shim, not the audio it will capture.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "browser to verify the microphone shim"):
        page.evaluate("() => window.__prepareVoiceFixture()")
        assert_mic_keep_alive_is_exact(page)
    expect(page.locator(".msg")).to_have_count(0, timeout=CONNECT_CEILING_MS)
    # The renderer must first acknowledge arming; the heartbeat wait starts afterward.
    with fail_after(
        BROWSER_COMMAND_TIMEOUT_S, "browser to arm the voice observer heartbeat"
    ):
        page.evaluate(
            """() => {
              const observation = window.__voiceUiObservation;
              observation.mutationRecords = 0;
              observation.heartbeatRecords = 0;
              observation.assistantAdditions = [];
              document.body.dataset.voiceObserverHeartbeat = String(performance.now());
            }"""
        )
    wait_for(
        page,
        "() => window.__voiceUiObservation?.heartbeatRecords > 0",
        None,
        "the DOM observer did not record its pre-utterance heartbeat",
        timeout_ms=GESTURE_CEILING_MS,
    )


def wait_for_new_voice_session(page: Page, previous_session: object) -> None:
    """Wait for the replacement conversation's greeting and ready connection."""
    page.wait_for_function(
        """(previous) => typeof openSessionId === "string"
          && openSessionId.length > 0 && openSessionId !== previous
          && document.getElementById("status")?.textContent === "listening" """,
        arg=previous_session,
        timeout=CONNECT_CEILING_MS,
    )


def warm_mic_for_gesture(page: Page) -> None:
    """Open the microphone through a cancelled hold before measuring a warm gesture."""
    presser, pointer = _pointer_event(page, buttons=1)
    presser.dispatch_event("pointerdown", pointer)
    try:
        page.wait_for_function(
            "() => voiceCaptureWasLive && nativeRows.size === 1",
            timeout=GESTURE_CEILING_MS,
        )
    finally:
        presser.dispatch_event("pointercancel", {**pointer, "buttons": 0})
    page.wait_for_function(
        "() => nativeRows.size === 0 && micTrack?.readyState === 'live'",
        timeout=GESTURE_CEILING_MS,
    )
    expect(page.locator("#mic")).to_have_attribute("aria-pressed", "false")


def spoken_fixture() -> str:
    """Encode the checked-in WAV without involving the app's service worker."""
    return base64.b64encode(SPOKEN_WAV.read_bytes()).decode("ascii")


def received(page: Page) -> list[Mapping[str, object]]:
    """Return every decoded server message observed on the real data channel."""
    return cast(
        "list[Mapping[str, object]]",
        page.evaluate("() => window.__voiceReceived || []"),
    )


def sent(page: Page) -> list[Mapping[str, object]]:
    """Return every decoded client message observed on the real data channel."""
    return cast(
        "list[Mapping[str, object]]",
        page.evaluate("() => window.__voiceSent || []"),
    )


def ui_observation(page: Page) -> Mapping[str, object]:
    """Return the DOM observer's bounded mutation and assistant evidence."""
    return cast(
        "Mapping[str, object]",
        page.evaluate("() => ({...window.__voiceUiObservation})"),
    )


def voice_gestures(page: Page) -> list[Mapping[str, object]]:
    """Return shipped voice start/end events with renderer-clock timestamps."""
    assert_v62_capture_probe_clean(page)
    return cast(
        "list[Mapping[str, object]]",
        page.evaluate("() => window.__voiceGestures || []"),
    )


def voice_visibility_events(page: Page) -> list[Mapping[str, object]]:
    """Return actual visibility events seen by the shipped document."""
    return cast(
        "list[Mapping[str, object]]",
        page.evaluate("() => window.__voiceVisibilityEvents || []"),
    )


def current_session_id(page: Page) -> str:
    """Return the non-empty session id owned by the shipped conversation."""
    # A blank conversation is named by the data channel's greeting, which can
    # land after `listening`; reading once raced it.
    wait_for(
        page,
        """() => (0, eval)("typeof openSessionId === 'string'")""",
        None,
        "the listening conversation was never named",
        timeout_ms=CONNECT_CEILING_MS,
    )
    # The greeting above already arrived, so the read is only a renderer round trip.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "browser to read the live session ID"):
        value = page.evaluate(
            """() => (0, eval)(
              "typeof openSessionId === 'string' ? openSessionId : null"
            )"""
        )
    assert isinstance(value, str), (
        f"the listening conversation had no current session id: {value!r}"
    )
    assert value, "the listening conversation had an empty current session id"
    return value


def wait_for(
    page: Page,
    predicate: str,
    argument: object,
    failure: str,
    *,
    timeout_ms: int = TURN_CEILING_MS,
) -> None:
    """Wait once for a product observable, then surface a behavioural failure."""
    try:
        page.wait_for_function(predicate, arg=argument, timeout=timeout_ms)
    except PlaywrightTimeoutError:
        raise AssertionError(f"{failure}. Sent={sent(page)!r}; received={received(page)!r}") from None


def voice_transcripts(page: Page, role: str) -> list[str]:
    """Return wire transcripts for one role."""
    return [
        str(message.get("text", "")).strip()
        for message in received(page)
        if message.get("type") == "transcript" and message.get("role") == role
    ]


def audio_turn_ids(page: Page) -> set[str]:
    """Return the correlated client turn ids put on the wire so far."""
    return {
        str(message["turn_id"])
        for message in sent(page)
        if message.get("type") == "audio_turn" and message.get("turn_id")
    }


def capture_turn_ids(page: Page) -> set[str]:
    """Return wire turn IDs and the IDs already armed and promoted by v62."""
    assert_v62_capture_probe_clean(page)
    started = cast(
        "list[str]",
        page.evaluate("() => window.__v62CaptureProbe?.started() || []"),
    )
    return audio_turn_ids(page) | set(started)


def _pointer_event(
    page: Page, *, buttons: int
) -> tuple[PointerDispatcher, dict[str, object]]:
    """Return the shipped mic control and one centered primary-pointer event."""
    mic = page.locator("#mic")
    box = mic.bounding_box()
    assert box is not None, "the microphone button was not on screen to press"
    event: dict[str, object] = {
        "pointerId": 1,
        "isPrimary": True,
        "button": 0,
        "buttons": buttons,
        "clientX": box["x"] + box["width"] / 2,
        "clientY": box["y"] + box["height"] / 2,
    }
    return cast("PointerDispatcher", mic), event


def press_held_utterance(page: Page) -> None:
    """Press the shipped mic and wait until its correlated turn opens."""
    previous_turn_ids = sorted(capture_turn_ids(page))
    presser, pointer = _pointer_event(page, buttons=1)
    presser.dispatch_event("pointerdown", pointer)
    wait_for(
        page,
        """(previousIds) => window.__v62CaptureProbe?.workers > 0
          ? window.__v62CaptureProbe.held().some((id) => !previousIds.includes(id))
          : (window.__voiceSent || []).some(
            (message) => message
              && message.type === "audio_turn"
              && message.phase === "begin"
              && !previousIds.includes(message.turn_id)
          )""",
        previous_turn_ids,
        "holding the shipped microphone button never opened a voice turn",
        timeout_ms=GESTURE_CEILING_MS,
    )


def play_spoken_fixture(page: Page) -> None:
    """Feed the checked-in real PCM fixture through the injected microphone."""
    page.evaluate(
        "(encoded) => window.__playVoiceFixture(encoded)",
        spoken_fixture(),
    )


def release_held_utterance(page: Page) -> None:
    """Release the same primary pointer that opened the held utterance."""
    releaser, pointer = _pointer_event(page, buttons=0)
    releaser.dispatch_event("pointerup", pointer)


def say_one_utterance(page: Page) -> None:
    """Hold the real mic control until the PCM fixture reports completion."""
    press_held_utterance(page)
    try:
        play_spoken_fixture(page)
    finally:
        release_held_utterance(page)


def session_turns_or_unmaterialized(
    page: Page, server: str, session_id: str
) -> Mapping[str, object]:
    """Read a session mid-flight; its row only exists once a first turn is stored.

    A 404 here means "no turn stored yet", so it reads as an empty session; every
    other failure still fails.
    """
    response = page.context.request.get(f"{server}/api/sessions/{session_id}")
    if response.status == 404:
        return {"turns": [], "materialized": False}
    assert response.ok, (
        f"the session {session_id!r} query returned {response.status}: {response.text()}"
    )
    payload = response.json()
    assert isinstance(payload, dict), f"invalid session payload: {payload!r}"
    return cast("Mapping[str, object]", payload)
