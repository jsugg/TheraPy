import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import vm from 'node:vm';
import {test} from 'node:test';

const code = await readFile(new URL('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js', import.meta.url), 'utf8');
const OFFSET = 2_000_000;

async function calibrate({delays = [30, 1], quantum = 128, silent = false, phaseLocked = false, pageErrorUs = 0, packetErrorUs = 0,
  brands = [{brand:'Chromium',version:'149'}], offsetUs = OFFSET} = {}) {
  let time = 1000, rate, node;
  const counts = {contexts:0, closed:0, packets:0, framesClosed:0, cancelled:0, stopped:0};
  const env = {
    performance: {timeOrigin:5_000_000, now:() => time + pageErrorUs / 1000},
    navigator: {userAgentData:{brands}},
    AudioData: class {}, AbortController, queueMicrotask, Blob, URL:{createObjectURL:() => 'blob:clock', revokeObjectURL() {}},
    setTimeout(callback, delay) {
      if (delay < 10) { time += delay; return setTimeout(callback, 0); }
      return setTimeout(callback, delay);
    }, clearTimeout,
  };
  env.AudioContext = class {
    constructor(options) {
      counts.contexts++;
      this.sampleRate = rate = options.sampleRate;
      this.state = 'suspended'; this.destination = {};
      this.audioWorklet = {addModule:async () => {}};
    }
    async resume() { this.state = 'running'; }
    async close() { counts.closed++; this.state = 'closed'; }
    createConstantSource() {
      return {offset:{value:0}, start() {}, stop() {}, disconnect() {},
        connect(destination) { destination.produce(); }};
    }
  };
  env.AudioWorkletNode = class {
    constructor() { node = this; this.port = {}; }
    connect() { queueMicrotask(() => node.port.onmessage({data:{frames:quantum,rate}})); }
    disconnect() {}
  };
  env.MediaStreamAudioDestinationNode = class {
    constructor() {
      this.track = {destination:this, stop() { counts.stopped++; }};
      this.stream = {getAudioTracks:() => [this.track], getTracks:() => [this.track]};
    }
    disconnect() {}
  };
  env.MediaStreamTrackProcessor = class {
    constructor({track}) {
      let deliver;
      const first = new Promise(resolve => { deliver = resolve; });
      track.destination.produce = () => {
        const renderWaitMs = phaseLocked ? 10 - time % 10
          : delays[Math.min(counts.packets, delays.length - 1)];
        time += renderWaitMs;
        // Chromium repackets rate/100 samples. An equal-size render block has no FIFO delay.
        const samples = rate / 100;
        const fifoUs = samples === quantum ? 0 : -quantum * 1e6 / rate;
        const timestamp = (env.performance.timeOrigin + time) * 1000 - offsetUs + fifoUs + packetErrorUs;
        time += 0.25;
        counts.packets++;
        deliver({done:false, value:{sampleRate:rate,numberOfFrames:samples,duration:10_000,timestamp,
          copyTo(pcm) { pcm.fill(silent ? 0 : 0.125); }, close() { counts.framesClosed++; }}});
      };
      this.readable = {getReader:() => ({read:() => first, cancel:async () => { counts.cancelled++; }})};
    }
  };
  vm.runInNewContext(code, env);
  const provider = new env.NativeCaptureClock.Provider({environment:env});
  try {
    return {bounds:await provider.ensure(), counts, rate, observations:provider.observations,
      supported:env.NativeCaptureClock.supported(env)};
  } finally { await provider.dispose(); }
}

function clockFor(env) {
  vm.runInNewContext(code, env);
  return env.NativeCaptureClock;
}

const capableEnv = (brands, without = null) => {
  const env = {
    navigator: {userAgentData:{brands}}, performance: {timeOrigin:5_000_000, now:() => 0},
    AudioContext: class {}, AudioWorkletNode: class {}, MediaStreamAudioDestinationNode: class {},
    MediaStreamTrackProcessor: class {}, AudioData: class {},
  };
  if (without === 'performance.now') delete env.performance.now;
  else if (without) delete env[without];
  return env;
};

const CURRENT = [
  [{brand:'Google Chrome',version:'158'}, {brand:'Chromium',version:'158'}, {brand:'Not=A?Brand',version:'99'}],
  [{brand:'Chromium',version:'158'}],
  [{brand:'Microsoft Edge',version:'158'}, {brand:'Chromium',version:'158'}],
  [{brand:'Google Chrome',version:'171'}, {brand:'Chromium',version:'171'}],
];

test('current Chrome, Chromium and Edge pass the runtime check and calibrate', async () => {
  for (const brands of CURRENT) {
    assert.equal(clockFor(capableEnv(brands)).supported(capableEnv(brands)), true, JSON.stringify(brands));
    // Chrome 158 stamps a page-built processor on the page's own origin.
    const pageOriginUs = 5_000_000 * 1000;
    for (const offsetUs of [OFFSET, pageOriginUs]) {
      const {bounds, supported} = await calibrate({brands, offsetUs});
      assert.equal(supported, true);
      assert.ok(bounds.lowerUs <= offsetUs && offsetUs <= bounds.upperUs, JSON.stringify({brands, offsetUs, bounds}));
      assert.ok(bounds.upperUs - bounds.lowerUs <= 8000);
    }
  }
});

test('a browser without the runtime capture APIs stays on the worklet', async () => {
  const chrome158 = CURRENT[0];
  for (const missing of ['MediaStreamTrackProcessor', 'AudioData', 'performance.now', 'AudioContext',
    'AudioWorkletNode', 'MediaStreamAudioDestinationNode']) {
    const env = capableEnv(chrome158, missing);
    const clock = clockFor(env);
    assert.equal(clock.supported(env), false, missing);
    const provider = new clock.Provider({environment:env});
    await assert.rejects(provider.ensure(), /capture_clock_unsupported/, missing);
  }
  for (const env of [capableEnv([{brand:'Firefox',version:'140'}]),
    Object.assign(capableEnv([]), {navigator:{}})]) {
    assert.equal(clockFor(env).supported(env), true);
  }
});

test('a Chrome 158 calibration that fails is refused', async () => {
  const brands = CURRENT[0];
  await assert.rejects(calibrate({brands, quantum:256}), /capture_clock_quantum/);
  await assert.rejects(calibrate({brands, silent:true}), /capture_clock_signal/);
});

test('native calibration refines an independent offset to an eight ms bracket', async () => {
  const {bounds, counts, rate, observations} = await calibrate();
  assert.ok(bounds.lowerUs <= OFFSET && OFFSET <= bounds.upperUs, JSON.stringify(bounds));
  assert.ok(bounds.upperUs - bounds.lowerUs <= 8000, 'a coarse admission bracket cannot prove the opening');
  assert.equal(rate / 100, 128, 'the calibration packet must equal the witnessed render quantum');
  assert.equal(observations.length, 2);
  assert.equal(bounds.lowerUs, Math.max(...observations.map(o => o.lowerUs)));
  assert.equal(bounds.upperUs, Math.min(...observations.map(o => o.upperUs)));
  assert.deepEqual(counts, {contexts:1, closed:1, packets:2, framesClosed:2, cancelled:2, stopped:2});
});

test('native calibration refuses unwitnessed quanta and silent packets', async () => {
  await assert.rejects(calibrate({quantum:256}), /capture_clock_quantum/);
  await assert.rejects(calibrate({silent:true}), /capture_clock_signal/);
});


test('fresh native observations vary their phase instead of repeating the full packet wait', async () => {
  const {bounds, observations} = await calibrate({phaseLocked:true});
  assert.ok(bounds.lowerUs <= OFFSET && OFFSET <= bounds.upperUs);
  assert.ok(bounds.upperUs - bounds.lowerUs <= 4000);
  assert.ok(observations.length > 1 && observations.length <= 16);
});


test('native press ownership survives independent timer clamp errors', async () => {
  const precise = await calibrate();
  assert.ok(precise.bounds.upperUs - precise.bounds.lowerUs <= 2500,
    'the opening needs a tighter bracket than the original one ms endpoint guards allow');
  for (const pageErrorUs of [-100, 100]) for (const packetErrorUs of [-100, 100]) {
    const {bounds} = await calibrate({delays:[0],pageErrorUs,packetErrorUs});
    assert.ok(bounds.lowerUs <= OFFSET && OFFSET <= bounds.upperUs);
    for (const pressErrorUs of [-100, 100]) for (const sourceErrorUs of [-100, 100]) {
      const actualPress = 9_000_000;
      const earliestKept = actualPress + pressErrorUs - bounds.lowerUs - sourceErrorUs;
      assert.ok(earliestKept >= actualPress - OFFSET,
        JSON.stringify({pageErrorUs,packetErrorUs,pressErrorUs,sourceErrorUs,bounds}));
    }
  }
});


test('native clock calibrates without UA-CH rather than accepting API presence as proof', async () => {
  const {bounds, counts, supported} = await calibrate({brands:[]});
  assert.equal(supported, true);
  assert.ok(bounds.lowerUs <= OFFSET && OFFSET <= bounds.upperUs);
  assert.ok(bounds.upperUs - bounds.lowerUs <= 8000);
  assert.deepEqual(counts, {contexts:1, closed:1, packets:2, framesClosed:2, cancelled:2, stopped:2});
});
