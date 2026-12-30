"""A ramp microphone and wire readers for the capture producers' DOM tests.

The microphone is a 16 kHz WebAudio source playing index ramps
(-(base + 1), -(base + 2), ...), which survive capture exactly, so every turn's
wire PCM says which samples it kept. Each request for the microphone gets its
own track, as a device would. In speech-band mode (`speak_in_band`) each index
keeps its magnitude and takes the sign of a 500 Hz square carrier, so the
hands-free detector's 180 Hz high-pass hears voice while every sample still
names its index (`decode_speech_band`). A ledger records the capture worker's commands
and messages and the clones `app.js` makes. The worker route adds a busy loop
on a test-only message, so a test can stall the shipped worker's thread.
"""

from __future__ import annotations

import array
import json
import math
from base64 import b64decode
from itertools import pairwise
from time import monotonic
from typing import Any, Final, cast
from urllib.parse import quote

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Route

from tests.suites.dom.harness import ORIGIN, PIN_WORKLET_CAPTURE, AppHarness
from tests.utils.gate_void import declare_void

WAIT_MS: Final = 8_000
RATE: Final = 16_000
#: The worker's capture-time margin and frame, in samples at 16 kHz.
MARGIN_SAMPLES: Final = 1_600
#: How far past its release a turn may run: the margin, plus the frames the release may lie in
#: (128), their block (128) and the rounding of the end up to a block (64).
CUT_SAMPLES: Final = MARGIN_SAMPLES + 320
FRAME_SAMPLES: Final = 160

#: Speech-band mode flips the ramp's sign every this many indices: a 500 Hz carrier at 16 kHz.
SPEECH_BAND_HALF_PERIOD: Final = 16

RAMP_MICROPHONE: Final = """(() => {
  const RATE = 16000;
  const SPEECH_BAND_HALF_PERIOD = SPEECH_BAND_HALF_PERIOD_VALUE;
  const context = new AudioContext({ sampleRate: RATE });
  const destination = context.createMediaStreamDestination();
  // Keeps the destination producing frames between ramps, as a device does.
  const keepAlive = context.createConstantSource();
  const silent = context.createGain();
  silent.gain.value = 0;
  keepAlive.connect(silent).connect(destination);
  keepAlive.start();
  const nativeClone = MediaStreamTrack.prototype.clone;
  const mic = { context, destination, requests: 0, speechBand: false };
  // The float for ramp index k that the capture quantizer (x * 0x8000 or x * 0x7fff) maps back to it.
  mic.sample = (k) => !mic.speechBand ? -k / 32768
    : Math.floor(k / SPEECH_BAND_HALF_PERIOD) % 2 ? (k + 0.5) / 32767 : -k / 32768;
  window.__rampMic = mic;
  // A second, independent consumer of the microphone, and what the page keeps instead of sending.
  // `runs` are the ramps it heard, and 0 to 0 for silence. A hole lies `at` this many samples,
  // between the ramp indexes `after` and `next`. See `void_a_lost_block`.
  mic.heard = null;
  mic.kept = [];
  const listen = async (reader, heard) => {
    let last = 0, endUs = null;
    for (;;) {
      const {done, value: frame} = await reader.read();
      if (done) return;
      const {numberOfFrames, sampleRate, timestamp} = frame;
      const data = new Float32Array(numberOfFrames);
      frame.copyTo(data, {planeIndex: 0, format: "f32-planar"});
      frame.close();
      // Frames come a few milliseconds late as a rule. Over 20 ms late the page counts sound as lost.
      if (endUs !== null && timestamp - endUs > 20_000) {
        heard.holes.push({at: heard.samples, after: last, next: Math.round(Math.abs(data[0]) * 32768),
          lostMs: Math.round((timestamp - endUs) / 1000)});
      }
      endUs = timestamp + numberOfFrames * 1e6 / sampleRate;
      heard.samples += numberOfFrames;
      for (const sample of data) {
        const index = Math.round(Math.abs(sample) * 32768);
        if (!heard.runs.length || index !== (last && last + 1)) heard.runs.push([index, index]);
        else heard.runs.at(-1)[1] = index;
        last = index;
      }
    }
  };
  try {
    const track = Reflect.apply(nativeClone, destination.stream.getAudioTracks()[0], []);
    const {readable} = new MediaStreamTrackProcessor({track, maxBufferSize: 3000});
    void listen(readable.getReader(), mic.heard = {samples: 0, holes: [], runs: []});
  } catch { /* no independent consumer here */ }
  addEventListener("load", () => {
    if (typeof captureRecoveryStore === "undefined" || !captureRecoveryStore?.retain) return;
    const retain = captureRecoveryStore.retain.bind(captureRecoveryStore);
    captureRecoveryStore.retain = (effect) => {
      mic.kept.push({id: effect.id, session: effect.session, disposition: effect.disposition ?? null, reason: effect.reason ?? null,
        pcm: Array.from(effect.pcm ?? effect.raw?.pcm ?? [])});
      return retain(effect);
    };
  });
  navigator.mediaDevices.getUserMedia = async () => {
    mic.requests += 1;
    await context.resume();
    const track = Reflect.apply(nativeClone, destination.stream.getAudioTracks()[0], []);
    return new MediaStream([track]);
  };
  mic.play = (samples, base) => context.resume().then(() => new Promise((resolve) => {
    const buffer = context.createBuffer(1, samples, RATE);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < samples; i += 1) data[i] = mic.speechBand ? mic.sample(base + 1 + i) : -(base + 1 + i) / 32768;
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(destination);
    source.onended = () => resolve(true);
    source.start();
    mic.source = source;
    mic.startedAt = context.currentTime;
  }));
  // Where the ramp is now, as a 1-based sample index (its value is minus this).
  mic.indexNow = () => Math.round((context.currentTime - mic.startedAt) * RATE);

  // What the producer owns: its workers (commands, messages, termination) and
  // the clones `app.js` makes of the microphone track.
  const ledger = { workers: [], clones: [] };
  window.__captureLedger = ledger;
  window.Worker = new Proxy(window.Worker, {
    construct(target, args) {
      const worker = Reflect.construct(target, args, target);
      if (!String(args[0] ?? "").includes("mic-capture-worker.js")) return worker;
      const record = { terminated: false, commands: [], messages: [], effects: [] };
      ledger.workers.push(record);
      const post = worker.postMessage.bind(worker);
      worker.postMessage = (message, ...rest) => {
        record.commands.push({
          cmd: message?.cmd ?? message?.type ?? null,
          type: message?.type ?? null,
          id: message?.id ?? null,
          run: message?.run ?? null,
          source: message?.source ?? null,
          lowerUs: message?.lowerUs ?? null,
          upperUs: message?.upperUs ?? null,
          inSetup: window.__inCaptureSetup === true,
          rampIndex: mic.indexNow(),
          heard: mic.heard?.samples ?? null,
        });
        return post(message, ...rest);
      };
      worker.addEventListener("message", (event) => {
        const data = event.data || {};
        if (typeof data.level === "number" || data.effect?.type === "level") return;
        if (data.type === "effect" || data.type === "effect-start") {
          const {type, source, id, first, end} = data.effect;
          if (type !== "level") record.effects.push({type, source, id, first, end});
        }
        record.messages.push({
          pcm: data.pcm instanceof Int16Array ? data.pcm.length : null,
          run: data.run ?? null,
          source: data.source ?? null,
          done: data.done === true,
          release: data.release === true,
          ready: data.ready === true,
        });
      });
      const terminate = worker.terminate.bind(worker);
      worker.terminate = () => {
        record.terminated = true;
        return terminate();
      };
      return worker;
    },
  });
  MediaStreamTrack.prototype.clone = function (...args) {
    const clone = Reflect.apply(nativeClone, this, args);
    ledger.clones.push(clone);
    return clone;
  };
  window.__captureRuns = [];
  window.addEventListener("therapy:capture-run", (event) => {
    window.__captureRuns.push(event.detail);
  });
})();""".replace("SPEECH_BAND_HALF_PERIOD_VALUE", str(SPEECH_BAND_HALF_PERIOD))


#: After RAMP_MICROPHONE: the ramp also plays inside each 16 kHz context the page opens on a
#: clone of the microphone, into the node it gets in place of the clone's source, so Chromium's
#: cross-context FIFO (whole 10 ms buffers inserted or dropped under load) is not on the path
#: (`army/D3-dom-ramp-input.md`). That input follows the clone's `enabled` and its end; a play
#: under way when the context attaches starts there at the sample the microphone is at.
#: `indexNow()` then reads that context's clock.
RAMP_IN_THE_CAPTURE_CONTEXT: Final = """(() => {
  const RATE = 16000;
  const mic = window.__rampMic;
  const microphones = new WeakSet();
  const rootOf = new WeakMap();
  const getUserMedia = navigator.mediaDevices.getUserMedia;
  navigator.mediaDevices.getUserMedia = async (...args) => {
    const stream = await getUserMedia(...args);
    for (const track of stream.getAudioTracks()) microphones.add(track);
    return stream;
  };
  const clone = MediaStreamTrack.prototype.clone;
  MediaStreamTrack.prototype.clone = function (...args) {
    const copy = Reflect.apply(clone, this, args);
    rootOf.set(copy, rootOf.get(this) ?? this);
    return copy;
  };
  const gates = new WeakMap();
  const enabled = Object.getOwnPropertyDescriptor(MediaStreamTrack.prototype, "enabled");
  Object.defineProperty(MediaStreamTrack.prototype, "enabled", {
    ...enabled,
    set(value) { Reflect.apply(enabled.set, this, [value]); gates.get(this)?.(); },
  });
  const stop = MediaStreamTrack.prototype.stop;
  MediaStreamTrack.prototype.stop = function (...args) {
    const result = Reflect.apply(stop, this, args);
    gates.get(this)?.();
    return result;
  };
  mic.inputs = [];
  mic.heard = null;  // This ramp does not pass through the microphone.
  const playInto = (input, samples, base, offset) => {
    const {context} = input;
    const buffer = context.createBuffer(1, samples, RATE);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < samples; i += 1) data[i] = mic.speechBand ? mic.sample(base + 1 + i) : -(base + 1 + i) / 32768;
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(input.node);
    const done = new Promise((resolve) => { source.onended = () => resolve(true); });
    source.start(0, offset / RATE);
    input.startedAt = context.currentTime - offset / RATE;
    return done;
  };
  const create = AudioContext.prototype.createMediaStreamSource;
  AudioContext.prototype.createMediaStreamSource = function (stream) {
    const track = stream?.getAudioTracks?.()[0];
    if (this === mic.context || this.sampleRate !== RATE || !track
        || !microphones.has(rootOf.get(track) ?? track)) {
      return Reflect.apply(create, this, [stream]);
    }
    const node = this.createGain();
    const silence = this.createConstantSource();
    silence.offset.value = 0;
    silence.connect(node);
    silence.start();
    const input = {context: this, node, track, silence, startedAt: null};
    const gate = () => {
      const on = Reflect.apply(enabled.get, track, []) && track.readyState === "live";
      node.gain.setValueAtTime(on ? 1 : 0, this.currentTime);
    };
    gates.set(track, gate);
    track.addEventListener("ended", gate);
    gate();
    mic.inputs.push(input);
    mic.input = input;
    const playing = mic.playing;
    if (playing) {
      const at = Number.isFinite(mic.startedAt) ? (mic.context.currentTime - mic.startedAt) * RATE : 0;
      const offset = Math.max(0, Math.round(at));
      if (offset < playing.samples) playInto(input, playing.samples, playing.base, offset);
    }
    return node;
  };
  const play = mic.play;
  mic.play = (samples, base) => {
    mic.playing = {samples, base};
    mic.startedAt = undefined;
    const outside = play(samples, base);
    const done = mic.input ? playInto(mic.input, samples, base, 0) : outside;
    return done.then((value) => { mic.playing = null; return value; });
  };
  const indexNow = mic.indexNow;
  mic.indexNow = () => mic.input?.startedAt == null
    ? indexNow()
    : Math.round((mic.input.context.currentTime - mic.input.startedAt) * RATE);
})();"""


#: After RAMP_MICROPHONE: every press is spoken into, from its start, for two seconds.
SPEAK_AT_EVERY_PRESS: Final = """(() => {
  const mic = window.__rampMic;
  let until = 0;
  const speak = (event) => {
    if (event.type === "pointerdown" && !event.target.closest?.("#mic")) return;
    if (mic.context.currentTime < until) return;
    until = mic.context.currentTime + 2;
    void mic.play(32_000, 0);
  };
  document.addEventListener("pointerdown", speak, true);
  document.addEventListener("therapy:voice-start", speak, true);
})();"""


def open_ramp_microphone(app: AppHarness, kind: str = "mstp", *, in_capture_context: bool = False) -> None:
    if kind == "worklet":
        app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.page.add_init_script(RAMP_MICROPHONE)
    if in_capture_context:
        app.page.add_init_script(RAMP_IN_THE_CAPTURE_CONTEXT)
    app.reopen()


def speak_in_band(app: AppHarness) -> None:
    """Later ramps play in speech-band mode, which a hands-free onset needs."""
    app.page.evaluate("() => { window.__rampMic.speechBand = true; }")


def speech_band_sample(index: int) -> int:
    return index if (index // SPEECH_BAND_HALF_PERIOD) % 2 else -index


def decode_speech_band(samples: list[int]) -> list[int]:
    """Speech-band PCM as the plain ramp it encodes; a sample off its carrier decodes positive,
    which is never a ramp sample."""
    return [-abs(sample) if sample == speech_band_sample(abs(sample)) else abs(sample) for sample in samples]


def go_live(app: AppHarness, kind: str = "mstp", *, microphone_delivers: bool = True) -> None:
    app.start_conversation(microphone_delivers=microphone_delivers)
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "(kind) => captureGraph?.kind === kind && captureSource !== null",
        arg=kind,
        timeout=WAIT_MS,
    )


def ask_for_relay_clock(app: AppHarness) -> None:
    """Have the capture worker ask the page to calibrate its clock.

    It asks once a packet's timestamp is not on the page clock. Push-to-talk delivers no packet
    before the press, so a test that refuses the clock earlier, or on any machine, asks itself.
    """
    app.page.evaluate("""() => captureGraph.worker.dispatchEvent(new MessageEvent('message', {data: {
      type: 'effect', effect: {type: 'native-relay-clock-needed', source: captureGraph.source.id},
    }}))""")


def hold(app: AppHarness) -> None:
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", { detail: { mode: "hold" } }),
        )"""
    )


#: Input that is continuous by construction, fed where each producer reads it (D3), for tests that
#: need the product to judge silence. On the processor, each frame the microphone clone delivers
#: is replaced by frames of `pulse` (zeros when null) stamped back to back from its first frame,
#: as many as the frame's end on the clone's clock covers, so a gap in delivery is filled rather
#: than passed on. On the worklet, the clone becomes a gain node fed inside the render context.
#: What the capture's ledger is given, read by read, comes back from `JUDGING_WORKER` with each
#: verdict in its place. Install after the ramp microphone, before the graph.
CONTINUOUS_INPUT: Final = """(pulse) => {
  const ledger = window.__captureLedger;
  const judged = window.__judgedInput = [];
  const processorInputs = new WeakMap();
  const LedgerWorker = window.Worker;
  window.Worker = new Proxy(LedgerWorker, {
    construct(target, args) {
      const worker = Reflect.construct(target, args, target);
      const made = judged.made = (judged.made ?? 0) + 1;
      const post = worker.postMessage.bind(worker);
      worker.postMessage = (message, ...rest) => {
        if (message.type === "attach") {
          const input = processorInputs.get(message.relayReadable);
          if (input) Object.assign(input, {worker: made, source: message.source});
        }
        return post(message, ...rest);
      };
      worker.addEventListener("message", ({data}) => {
        if (data?.type === "__judged") judged.push({...data.entry, worker: made});
        else if (data?.type === "effect"
          && ["not-recorded", "sealed", "draft", "discarded", "refused"].includes(data.effect?.type)) {
          judged.push({verdict: data.effect.type});
        }
      });
      return worker;
    },
  });
  const value = pulse ? (n) => (n % pulse.period === pulse.at ? pulse.value : 0) : () => 0;
  const inputs = window.__captureInputs = [];
  const NativeProcessor = window.MediaStreamTrackProcessor;
  window.MediaStreamTrackProcessor = function (init) {
    const real = new NativeProcessor(init);
    if (!ledger.clones.includes(init?.track)) return real;
    const reader = real.readable.getReader();
    const entry = {kind: "processor"};
    inputs.push(entry);
    const pending = [];
    let anchor = null;
    let count = 0;
    const readable = new ReadableStream({
      async pull(controller) {
        while (!pending.length) {
          const {done, value: frame} = await reader.read();
          if (done) { controller.close(); return; }
          const {sampleRate: rate, numberOfFrames: size, timestamp} = frame;
          frame.close();
          anchor ??= timestamp;
          const until = timestamp + size * 1e6 / rate;
          while (anchor + (count + size) * 1e6 / rate <= until + 1) {
            const data = new Float32Array(size);
            for (let i = 0; i < size; i += 1) data[i] = value(count + i);
            const at = Math.round(anchor + count * 1e6 / rate);
            pending.push(new AudioData({format: "f32-planar", sampleRate: rate, numberOfFrames: size,
              numberOfChannels: 1, timestamp: at, data}));
            count += size;
          }
        }
        controller.enqueue(pending.shift());
      },
      cancel: (reason) => reader.cancel(reason),
    }, {highWaterMark: 0});
    processorInputs.set(readable, entry);
    return {readable, get discardedFrames() { return real.discardedFrames === undefined ? undefined : 0; }};
  };
  const nativeSource = AudioContext.prototype.createMediaStreamSource;
  AudioContext.prototype.createMediaStreamSource = function (stream) {
    const track = stream?.getAudioTracks?.()[0] ?? null;
    if (this === window.__rampMic.context || !ledger.clones.includes(track)) return nativeSource.call(this, stream);
    const node = this.createGain();
    const input = pulse ? this.createBufferSource() : this.createConstantSource();
    if (pulse) {
      input.buffer = this.createBuffer(1, pulse.period, this.sampleRate);
      input.buffer.getChannelData(0)[pulse.at] = pulse.value;
      input.loop = true;
    } else {
      input.offset.value = 0;
    }
    input.connect(node);
    input.start();
    const entry = {kind: "render", into: []};
    inputs.push(entry);
    node.connect = (destination, ...rest) => {
      entry.into.push(destination?.constructor?.name ?? null);
      return GainNode.prototype.connect.call(node, destination, ...rest);
    };
    return node;
  };
}"""

#: Through the verdict, require contiguous raw processor reads and reads of their marked
#: output on the same worker and source. For the worklet, require its in-context input
#: and no dropped quanta.
_JUDGED_INPUT: Final = """(verdicts) => {
  const judged = window.__judgedInput;
  const at = judged.findIndex((entry, i) => entry.verdict
    && judged.slice(0, i + 1).filter((e) => e.verdict).length === verdicts);
  if (at < 0) return null;
  const reads = judged.slice(0, at).filter((entry) => entry.type);
  const last = new Map();
  const breaks = [];
  for (const read of reads.filter((entry) => entry.at !== null && entry.type !== "eof")) {
    const key = `${read.worker}:${read.source}`;
    const before = last.get(key);
    if (before && Math.abs(read.at - (before.at + before.n * 1e6 / before.rate)) > 1) breaks.push([before, read]);
    last.set(key, read);
  }
  const inputs = window.__captureInputs;
  const processorRead = (input, match) => reads.some(entry => match(entry)
    && entry.worker === input.worker && entry.source === input.source);
  return {kinds: [...new Set(inputs.map((input) => input.kind))], read: reads.some((e) => e.type === "read"),
    breaks: breaks.slice(0, 3), drops: reads.reduce((total, entry) => total + (entry.dropped || 0), 0),
    graphReadsIt: inputs.some((input) => input.kind === "render" ? input.into.includes("AudioWorkletNode")
      : processorRead(input, entry => entry.type === "native-raw-span")
        && processorRead(input, entry => entry.relayed))};
}"""

#: The shipped capture worker behind a module that reports each read and end of stream its ledger
#: accepts, in order with the worker's own messages.
_JUDGING_WORKER: Final = """import {{TurnLedger}} from "{ledger}";
import "{path}?shipped";
const accept = TurnLedger.prototype.accept;
TurnLedger.prototype.accept = function (event) {{
  const raw = event.type === "native-raw-span";
  if (raw || event.type === "read" || event.type === "eof") {{
    self.postMessage({{type: "__judged", entry: {{type: event.type, source: event.source,
      at: event.timestampUs ?? null,
      n: raw ? event.end - event.first : event.pcm?.length ?? 0,
      rate: raw ? 16000 : event.rate ?? null,
      relayed: event.frameBlocks?.some(block => block.relayFirst !== undefined) ?? false,
      dropped: raw ? event.losses.length : event.dropped ?? 0}}}});
  }}
  return accept.call(this, event);
}};
"""


def route_judging_worker(app: AppHarness) -> None:
    """Serve the capture worker behind `_JUDGING_WORKER`, for workers made from now on."""

    def judging(route: Route) -> None:
        path = route.request.url.split("localhost", 1)[-1]
        ledger = path.rsplit("/", 1)[0] + "/turn-ledger.js"
        route.fulfill(status=200, content_type="text/javascript",
                      body=_JUDGING_WORKER.format(ledger=ledger, path=path))

    app.page.context.route(lambda url: url.endswith("/mic-capture-worker.js"), judging)


def feed_continuous_input(app: AppHarness, pulse: dict[str, float] | None = None) -> None:
    """Reopen with `CONTINUOUS_INPUT` after the init scripts already added: the capture workers
    are made as the page loads."""
    route_judging_worker(app)
    app.page.add_init_script(f"({CONTINUOUS_INPUT})({json.dumps(pulse)})")
    app.reopen()


def assert_judged_input_had_no_gap(app: AppHarness, producer: str, verdicts: int = 1) -> None:
    """Precondition for a test that expects `no_sound`: once the producer has given `verdicts`
    verdicts, the input it judged came from `CONTINUOUS_INPUT` and had no gap."""
    app.page.wait_for_function(f"(v) => ({_JUDGED_INPUT})(v) !== null", arg=verdicts, timeout=WAIT_MS)
    judged = app.page.evaluate(_JUDGED_INPUT, verdicts)
    expected = (
        {"kinds": ["processor"], "read": True, "breaks": [], "drops": 0, "graphReadsIt": True}
        if producer == "mstp"
        else {"kinds": ["render"], "read": True, "breaks": [], "drops": 0, "graphReadsIt": True}
    )
    assert judged == expected, ("the input the product judged was not continuous", judged)


def release(app: AppHarness) -> None:
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", { detail: { cancelled: false } }),
        )"""
    )


def wait_for_phase(app: AppHarness, phase: str, count: int = 1, *, timeout: int = WAIT_MS) -> None:
    """Wait until every peer's channels together carry `count` messages of `phase`."""
    app.page.wait_for_function(
        """([want, count]) => window.__rtc.peers
            .flatMap((peer) => peer.channels || [])
            .flatMap((channel) => channel.sent || [])
            .map((raw) => JSON.parse(raw))
            .filter((message) => message.type === "audio_turn" && message.phase === want)
            .length >= count""",
        arg=[phase, count],
        timeout=timeout,
    )


def play(app: AppHarness, samples: int, base: int) -> None:
    app.page.evaluate("([n, base]) => window.__rampMic.play(n, base)", [samples, base])


def wire_turns(app: AppHarness) -> dict[str, list[int]]:
    """Each turn's PCM as it went on the wire, in sequence order, once per seq."""
    chunks: dict[str, dict[int, str]] = {}
    for message in app.sent_on_every_peer():
        if message.get("type") != "audio_turn" or message.get("phase") != "chunk":
            continue
        turn_id = cast("str", message["turn_id"])
        chunks.setdefault(turn_id, {})[cast("int", message["seq"])] = cast(
            "str", message["pcm"]
        )
    turns: dict[str, list[int]] = {}
    for turn_id, by_seq in chunks.items():
        samples = array.array("h")
        for seq in sorted(by_seq):
            samples.frombytes(b64decode(by_seq[seq]))
        turns[turn_id] = samples.tolist()
    return turns


def wire_turn_order(app: AppHarness) -> list[str]:
    order: list[str] = []
    for message in app.sent_on_every_peer():
        if message.get("type") == "audio_turn" and message.get("phase") == "begin":
            turn_id = cast("str", message["turn_id"])
            if turn_id not in order:
                order.append(turn_id)
    return order


def assert_whole_ramp(samples: list[int], base: int, length: int) -> None:
    """The ramp is present from its first sample to its last, with nothing inside."""
    first = -(base + 1)
    assert first in samples, f"ramp {base} never reached the turn"
    start = samples.index(first)
    kept = samples[start : start + length]
    for offset in range(length):
        sample = kept[offset] if offset < len(kept) else None
        assert sample == -(base + 1 + offset), (
            f"ramp {base} has a hole, an insert or a foreign sample at {offset}: "
            f"{kept[max(0, offset - 3) : offset + 3]}"
        )


def ramp_span(samples: list[int]) -> tuple[int, int, bool]:
    """First and last 1-based ramp index a turn holds, and whether it is unbroken.

    Unbroken means every sample from the first ramp sample to the last is the
    next ramp index: an inserted zero or any other foreign sample breaks it.
    """
    positions = [position for position, sample in enumerate(samples) if sample < 0]
    if not positions:
        return (0, 0, False)
    indexes = [-sample for sample in samples[positions[0] : positions[-1] + 1]]
    unbroken = indexes == list(range(indexes[0], indexes[0] + len(indexes)))
    return (indexes[0], indexes[-1], unbroken)


_LOSS_EVIDENCE: Final = """() => window.__rampMic?.heard ? {
  ...__rampMic.heard,
  kept: __rampMic.kept,
  speechBand: __rampMic.speechBand,
  gestures: __captureLedger.workers.flatMap(({commands}) => commands),
} : null"""

_SAVED_RECORDINGS: Final = """id => captureRecoveryStore.items()
  .filter(entry => entry.durable && entry.record.id === id).map(({record}) => ({
    id: record.id, session: record.session, pcm: Array.from(record.effect.pcm ?? record.effect.raw?.pcm ?? []),
  }))"""


def _breaks(samples: list[int]) -> set[tuple[int, int]]:
    """Where the ramp in `samples` does not go on to its next index, silence inside it included."""
    spoken = [position for position, sample in enumerate(samples) if sample]
    indexes = [-sample for sample in samples[spoken[0] : spoken[-1] + 1]]
    return {(before, after) for before, after in pairwise(indexes) if after != (before and before + 1)}


class MissingLiveAudio(AssertionError):
    def __init__(self, session: str, turn: str) -> None:
        super().__init__("my captured voice message carried no recorded audio")
        self.session = session
        self.turn = turn


def _accepted(app: AppHarness, failure: MissingLiveAudio, pcm: list[int]) -> bool:
    url = f"{ORIGIN}api/sessions/{quote(failure.session, safe='')}/voice-turns/{quote(failure.turn, safe='')}"
    body = array.array("h", pcm).tobytes()
    return any(
        request.method == "POST" and request.url.partition("?")[0] == url
        and request.post_data_buffer == body
        and (response := request.existing_response) is not None and response.ok
        for request in app.page.requests()
    )


def void_a_lost_block(app: AppHarness, failure: Exception) -> None:
    """Only a missing live chunk on this turn can be explained by a microphone gap."""
    if not isinstance(failure, MissingLiveAudio) or not failure.session:
        return
    try:
        evidence = cast("dict[str, Any] | None", app.page.evaluate(_LOSS_EVIDENCE))
    except PlaywrightError:
        return
    if evidence is None:
        return
    runs = cast("list[list[int]]", evidence["runs"])
    # A hole may swallow a piece of the ramp, which is then still one ramp.
    ramps: list[list[int]] = []
    for start, end in runs:
        if ramps and any(hole["after"] == ramps[-1][1] and hole["next"] == start > hole["after"]
                         for hole in evidence["holes"]):
            ramps[-1][1] = end
        else:
            ramps.append([start, end])
    for turn in evidence["kept"]:
        if turn["id"] != failure.turn or turn["session"] != failure.session:
            continue
        pcm = decode_speech_band(turn["pcm"]) if evidence["speechBand"] else turn["pcm"]
        first, last, _ = ramp_span(pcm)
        gestures = {gesture["type"]: gesture for gesture in evidence["gestures"] if gesture["id"] == turn["id"]}
        ramp = next((ramp for ramp in ramps if ramp[0] <= first <= ramp[1]), None)
        if turn["reason"] != "producer_drop" or "arm" not in gestures or ramp is None:
            continue
        # The consumer reads at most a frame or two behind the page's own gestures.
        opened = gestures["arm"]["heard"] - 2 * FRAME_SAMPLES
        closed = gestures["release"]["heard"] + CUT_SAMPLES if "release" in gestures else math.inf
        hole = next((hole for hole in evidence["holes"] if opened <= hole["at"] <= closed), None)
        if hole is None:
            continue
        starts, ends = ramp
        if starts <= gestures["arm"]["rampIndex"] <= ends:
            starts = gestures["arm"]["rampIndex"] + 1 + FRAME_SAMPLES
        if "release" in gestures and starts <= gestures["release"]["rampIndex"] <= ends:
            ends = gestures["release"]["rampIndex"]
        released = "release" in gestures or turn["disposition"] == "unsent-incomplete"
        recording = {"id": failure.turn, "session": failure.session, "pcm": turn["pcm"]}
        try:
            # The channel can close the turn before IndexedDB commits or the upload returns.
            deadline = monotonic() + 1.0
            recovered = False
            for _ in range(21):
                if recording in app.page.evaluate(_SAVED_RECORDINGS, failure.turn) or _accepted(app, failure, turn["pcm"]):
                    recovered = True
                    break
                if monotonic() >= deadline:
                    break
                app.page.wait_for_timeout(50)
            sent = wire_turns(app)
        except PlaywrightError:
            return
        declare_void(
            "stimulus",
            "the test microphone lost a block",
            {"turn": turn["id"], "hole": hole, "kept": [first, last], "failure": str(failure)[:300]},
            pending={
                "the turn is live": False,
                "the turn is held back": turn["id"] not in sent,
                "the same recording was accepted or saved": recovered,
                "the page kept what was heard as it was heard": _breaks(pcm) <= {
                    (before[1], after[0]) for before, after in pairwise(runs)
                },
                "the page lost nothing else": first <= starts and (last >= ends or not released),
            },
            explains={"the turn is live": f"the microphone delivered nothing for {hole['lostMs']} ms"},
        )


def whole_from(samples: list[int], index: int) -> bool:
    """Whether every ramp sample from `index` to the last one is there, with nothing inside.

    Between two turns the page switches the microphone off, so what a turn holds from before
    its own press may be followed by silence.
    """
    if -index not in samples:
        return False
    return ramp_span(samples[samples.index(-index):])[2]


def route_stallable_worker(app: AppHarness) -> None:
    """Serve the shipped worker behind a listener that busy-loops on `__stall`."""

    def stallable(route: Route) -> None:
        # Imported statically, so the shipped handler is installed before any
        # message is delivered; this listener only adds a busy loop.
        path = route.request.url.split("localhost", 1)[-1]
        route.fulfill(
            status=200,
            content_type="text/javascript",
            body=(
                f'import "{path}?shipped";\n'
                'const productionHandler = self.onmessage;\n'
                'self.onmessage = (event) => {\n'
                '  if (event.data?.cmd !== "__stall") return productionHandler.call(self, event);\n'
                "  const until = performance.now() + event.data.ms;\n"
                "  while (performance.now() < until) { /* busy */ }\n"
                "};\n"
            ),
        )

    app.page.context.route(
        lambda url: url.endswith("/mic-capture-worker.js"), stallable
    )


def reconnect_mid_turn(app: AppHarness) -> None:
    """Replace the carrying peer, and with it the microphone, mid-turn, as the owner's own
    "try again" does: a retry of the app's own keeps the microphone somebody is speaking into."""
    before = app.page.evaluate("() => window.__rtc.peers.length")
    app.close_channel()
    app.page.evaluate(
        "() => { cancelConnectionAttempt(); Reconnect.stop(); startConversation().catch(observeConnectionRejection); }"
    )
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count", arg=before, timeout=WAIT_MS
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()


def zero_runs(samples: list[int]) -> list[dict[str, int]]:
    """Each run of zeros inside a turn's ramp: where it starts (ramp index before it), how long it
    is, and how far the ramp resumes after it (0 is an exact resume, an insert)."""
    runs: list[dict[str, int]] = []
    k = 0
    while k < len(samples):
        if samples[k] == 0 and k > 0 and samples[k - 1] < 0:
            start = k
            while k < len(samples) and samples[k] == 0:
                k += 1
            if k < len(samples) and samples[k] < 0:
                runs.append({"after_ramp": -samples[start - 1], "zeros": k - start,
                             "skipped": -samples[k] - (-samples[start - 1]) - 1})
            continue
        k += 1
    return runs


#: Evidence: every outcome and continuity report the live graph's ledger gives, with its reason.
_LEDGER_REASONS: Final = """() => {
  const seen = window.__ledgerReasons = [];
  captureGraph.worker.addEventListener("message", ({data}) => {
    const effect = data?.effect;
    if (!["effect", "effect-start"].includes(data?.type) || !effect) return;
    if (["draft", "not-recorded", "publication", "sealed", "overlap"].includes(effect.type)
      || effect.name === "capture.continuity") {
      seen.push({type: effect.type, id: effect.id ?? null, reason: effect.reason ?? null,
        continuity: effect.continuity ?? null, gaps: effect.gaps ?? null, first: effect.first ?? null,
        end: effect.end ?? null});
    }
  });
}"""


def observe_ledger_reasons(app: AppHarness) -> None:
    app.page.evaluate(_LEDGER_REASONS)


def ledger_reasons(app: AppHarness) -> list[dict[str, object]]:
    return cast("list[dict[str, object]]", app.page.evaluate("() => window.__ledgerReasons ?? []"))
