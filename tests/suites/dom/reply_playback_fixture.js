(() => {
  const probe = window.__replyProbe = {
    edges: [],
    peaks: {},
    voicedSeconds: {},
    starts: [],
    sampleTrace: [],
    deferPreparation: false,
  };
  const context = new AudioContext();
  const microphone = context.createMediaStreamDestination();
  const input = context.createOscillator();
  const speech = context.createGain();
  speech.gain.value = 0;
  input.connect(speech).connect(microphone);
  input.start();
  navigator.mediaDevices.getUserMedia = async () => {
    await context.resume();
    return new MediaStream([microphone.stream.getAudioTracks()[0].clone()]);
  };
  probe.speech = on => { speech.gain.value = on ? 0.4 : 0; };

  const sinkProcessor = new Blob([`
    class ReplyOutput extends AudioWorkletProcessor {
      process(inputs, outputs) {
        const input = inputs[0]?.[0];
        const output = outputs[0][0];
        const right = outputs[0][1];
        if (input) output.set(input);
        if (inputs[0]?.[1]) right.set(inputs[0][1]);
        const samples = output.slice();
        const reference = right.slice();
        this.port.postMessage({frame: currentFrame, samples, reference}, [samples.buffer, reference.buffer]);
        return true;
      }
    }
    registerProcessor("reply-output", ReplyOutput);
  `], {type: "text/javascript"});
  const sinkModule = URL.createObjectURL(sinkProcessor);
  probe.ready = context.audioWorklet.addModule(sinkModule)
    .then(() => context.resume())
    .finally(() => URL.revokeObjectURL(sinkModule));
  const SILENCE_THRESHOLD = 0.015;
  const CODE = Object.freeze({base: 0.1, step: 0.02, segmentSeconds: 0.100, windowFrames: 256, reference: 0.5});
  // Measured position lag is at most 16.6 ms; 50 ms leaves margin for reference uncertainty.
  const POSITION_ALLOWANCE_SECONDS = 0.050;
  probe.code = CODE;
  probe.positionAllowanceSeconds = POSITION_ALLOWANCE_SECONDS;
  probe.decodeTrace = [];
  const sinks = new Map();
  const observations = new Map();
  const frameNow = () => Math.ceil(context.currentTime * context.sampleRate);

  function decode(record, frame, samples, reference) {
    if (!record.coded) return null;
    let added = 0;
    for (let index = 0; index < samples.length; index++) {
      const minimumReference = record.sourceFrames < CODE.windowFrames ? CODE.reference / 2 : 0.0001;
      if (reference[index] < minimumReference) continue;
      const value = samples[index] * CODE.reference / reference[index];
      record.sourceFrames++;
      added++;
      record.window[record.cursor] = value;
      record.cursor = (record.cursor + 1) % CODE.windowFrames;
      record.windowCount = Math.min(CODE.windowFrames, record.windowCount + 1);
    }
    if (!added) return null;
    const end = record.sourceFrames / context.sampleRate;
    if (record.windowCount < CODE.windowFrames) {
      record.pendingPrefix.push({frame, end});
      record.lastDecoded = {segment: 0, sourcePosition: end, mismatch: false};
      return record.lastDecoded;
    }
    let low = Infinity;
    let high = -Infinity;
    for (let index = 0; index < record.windowCount; index++) {
      low = Math.min(low, record.window[index]);
      high = Math.max(high, record.window[index]);
    }
    const level = (low + high) / 2;
    const segment = Math.max(0, Math.round((level - CODE.base) / CODE.step));
    const decidedLevel = CODE.base + segment * CODE.step;
    const decidedDistance = Math.abs(level - decidedLevel);
    const otherDistance = Math.min(
      Math.abs(level - (decidedLevel - CODE.step)),
      Math.abs(level - (decidedLevel + CODE.step)),
    );
    const start = Math.max(0, (record.sourceFrames - record.windowCount) / context.sampleRate);
    const uncertainty = CODE.windowFrames / context.sampleRate;
    const expectedLow = Math.max(0, Math.floor((start - uncertainty) / CODE.segmentSeconds));
    const expectedHigh = Math.floor((end + uncertainty) / CODE.segmentSeconds);
    const mismatch = segment < expectedLow || segment > expectedHigh;
    const physicalStraddle = Math.floor(start / CODE.segmentSeconds) !== Math.floor(end / CODE.segmentSeconds);
    const straddles = expectedLow !== expectedHigh;
    const margin = otherDistance - decidedDistance;
    for (const pending of record.pendingPrefix) {
      const prefixDistance = Math.abs(level - CODE.base);
      const prefixOther = Math.min(Math.abs(level - (CODE.base - CODE.step)), Math.abs(level - (CODE.base + CODE.step)));
      const prefixMargin = prefixOther - prefixDistance;
      record.misdecodes += Number(segment !== 0);
      record.decodedBlocks++;
      record.minMargin = Math.min(record.minMargin, prefixMargin);
      record.minNonStraddleMargin = Math.min(record.minNonStraddleMargin, prefixMargin);
      if (record.id === 77) probe.decodeTrace.push([
        pending.frame, 0, prefixDistance, prefixOther, prefixMargin,
        0, 0, 0, Number(segment !== 0), 1, pending.end * 1000, 0,
      ]);
    }
    record.pendingPrefix = [];
    record.misdecodes += Number(mismatch);
    record.decodedBlocks++;
    record.straddles += Number(straddles);
    record.minMargin = Math.min(record.minMargin, margin);
    if (!straddles) record.minNonStraddleMargin = Math.min(record.minNonStraddleMargin, margin);
    record.lastCarrierPeak = (high - low) / 2;
    if (record.id === 77) {
      probe.decodeTrace.push([
        frame, segment, decidedDistance, otherDistance, margin,
        expectedLow, expectedHigh, Number(straddles), Number(mismatch), 0, end * 1000, Number(physicalStraddle),
      ]);
    }
    record.lastDecoded = {segment, sourcePosition: end, carrierPeak: (high - low) / 2, mismatch};
    return record.lastDecoded;
  }

  function updatePosition(record, observation, decoded) {
    const delta = decoded.segment - record.stopSegment;
    observation.maxDecodedSegment = Math.max(observation.maxDecodedSegment, decoded.segment);
    observation.maxSegmentDelta = Math.max(observation.maxSegmentDelta, delta);
    observation.rawLagMs = Math.max(observation.rawLagMs, 1000 * (decoded.sourcePosition - record.stopPosition));
  }

  function judge(record, observation, frame, peak, decoded, length) {
    if (peak < SILENCE_THRESHOLD) {
      record.silent = true;
      observation.silentBlocks++;
      return;
    }
    const position = decoded ?? record.lastDecoded ?? {segment: 0, sourcePosition: 0, mismatch: false};
    observation.decodeErrors += Number(position.mismatch);
    let kind = null;
    if (record.silent) kind = "sound_after_silence";
    else if (position.sourcePosition > record.stopPosition + POSITION_ALLOWANCE_SECONDS) kind = "media_advanced_after_stop";
    if (kind) {
      observation.violationPeak = Math.max(observation.violationPeak, peak);
      observation.reason ??= {
        kind, frame, decodedSegment: position.segment, stopSegment: record.stopSegment,
        sourcePosition: position.sourcePosition, stopPosition: record.stopPosition,
        allowanceSeconds: POSITION_ALLOWANCE_SECONDS,
      };
    } else {
      observation.trailingPeak = Math.max(observation.trailingPeak, peak);
      observation.trailingFrames = Math.max(observation.trailingFrames, frame + length - observation.fromFrame);
    }
  }

  function collect(record, frame, samples, reference) {
    const decoded = decode(record, frame, samples, reference);
    const first = Math.max(0, record.fromFrame - frame);
    let peak = 0;
    for (let index = first; index < samples.length; index++) {
      peak = Math.max(peak, Math.abs(samples[index]));
    }
    probe.peaks[record.id] = Math.max(probe.peaks[record.id] || 0, peak);
    if (peak >= SILENCE_THRESHOLD) {
      probe.voicedSeconds[record.id] = (probe.voicedSeconds[record.id] || 0) +
        (samples.length - first) / record.sampleRate;
    }
    const observation = record.observation;
    if (observation && decoded) updatePosition(record, observation, decoded);
    if (observation && first < samples.length) {
      judge(record, observation, frame, peak, decoded, samples.length);
    }
    if (record.id === 77 && probe.sampleTrace.length < 12) {
      probe.sampleTrace.push({
        frame, cut: record.fromFrame, receivedFrame: frameNow(), peak,
        decoded: decoded?.segment, stopPosition: record.stopPosition,
        paused: record.element.paused, muted: record.element.muted, time: record.element.currentTime,
      });
    }
  }

  function newObservation(fromFrame) {
    return {
      fromFrame, sampleRate: context.sampleRate, segmentSeconds: CODE.segmentSeconds,
      allowanceSeconds: POSITION_ALLOWANCE_SECONDS, stopPositions: [],
      maxDecodedSegment: -1, maxSegmentDelta: -Infinity, rawLagMs: -Infinity, decodeErrors: 0,
      violationPeak: 0, trailingPeak: 0, trailingFrames: 0, silentBlocks: 0, reason: null,
    };
  }

  function bindObservation(record, observation) {
    record.observation = observation;
    record.fromFrame = observation.fromFrame;
    record.silent = false;
    record.stopPosition ??= 0;
    record.stopSegment = Math.floor(record.stopPosition / CODE.segmentSeconds);
    observation.stopPositions.push(record.stopPosition);
    if (record.lastDecoded) updatePosition(record, observation, record.lastDecoded);
  }

  probe.checkStopPositions = (positions, stopPosition, delayFrames = 0) => {
    const observation = newObservation(0);
    const record = {stopSegment: Math.floor(stopPosition / CODE.segmentSeconds), stopPosition, silent: false};
    positions.forEach((position, index) => {
      judge(record, observation, delayFrames + index * 128, position === null ? 0 : 0.1, {
        segment: Math.floor((position ?? 0) / CODE.segmentSeconds),
        sourcePosition: position ?? 0, mismatch: false,
      }, 128);
    });
    return observation;
  };
  function watch(element, id) {
    const old = sinks.get(element);
    if (old) {
      old.id = id;
      old.fromFrame = frameNow();
      return;
    }
    const source = element instanceof AudioBufferSourceNode ? element : element.srcObject
      ? context.createMediaStreamSource(element.captureStream())
      : context.createMediaElementSource(element);
    const output = new AudioWorkletNode(source.context, "reply-output", {
      channelCount: 2, channelCountMode: "explicit", channelInterpretation: "discrete",
      outputChannelCount: [2],
    });
    const record = {
      id, element, coded: !element.srcObject, observation: null,
      fromFrame: Math.ceil(source.context.currentTime * source.context.sampleRate), sampleRate: source.context.sampleRate,
      silent: false, stopPosition: null, stopSegment: 0,
      sourceFrames: 0, window: new Float32Array(CODE.windowFrames), windowCount: 0, cursor: 0,
      misdecodes: 0, decodedBlocks: 0, straddles: 0, minMargin: Infinity,
      minNonStraddleMargin: Infinity, pendingPrefix: [],
    };
    if (observations.has(id)) bindObservation(record, observations.get(id));
    sinks.set(element, record);
    output.port.onmessage = ({data: {frame, samples, reference}}) => collect(record, frame, samples, reference);
    source.connect(output).connect(source.context.destination);
  }
  probe.watch = watch;
  probe.observeBufferedReply = (id = 77, duration = 4) => {
    const decodeAudioData = AudioContext.prototype.decodeAudioData;
    const installed = new WeakSet();
    AudioContext.prototype.decodeAudioData = async function (...args) {
      if (!installed.has(this)) {
        installed.add(this);
        const url = URL.createObjectURL(sinkProcessor);
        try { await this.audioWorklet.addModule(url); }
        finally { URL.revokeObjectURL(url); }
      }
      return decodeAudioData.apply(this, args);
    };
    const start = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...args) {
      if (installed.has(this.context) && Math.abs(this.buffer?.duration - duration) < 0.001) {
        this.disconnect();
        watch(this, id);
        probe.starts.push({id, at: args[1] || 0});
      }
      return start.apply(this, args);
    };
  };
  probe.reset = id => {
    delete probe.peaks[id];
    if (id === 77) probe.sampleTrace = [];
    const observation = newObservation(frameNow());
    observations.set(id, observation);
    for (const record of sinks.values()) {
      if (record.id !== id) continue;
      bindObservation(record, observation);
    }
  };
  probe.stopObservation = id => observations.get(id);
  probe.markPosition = id => {
    for (const record of sinks.values()) {
      if (id === undefined || record.id === id) record.stopPosition = record.element.currentTime;
    }
  };
  probe.restart = id => {
    delete probe.peaks[id];
    observations.delete(id);
    probe.decodeTrace = [];
    for (const record of sinks.values()) {
      if (record.id !== id) continue;
      Object.assign(record, {
        sourceFrames: 0, windowCount: 0, cursor: 0, pendingPrefix: [],
        misdecodes: 0, decodedBlocks: 0, straddles: 0, minMargin: Infinity,
        minNonStraddleMargin: Infinity, lastDecoded: null, stopPosition: null, observation: null,
        fromFrame: frameNow(),
      });
      record.window.fill(0);
    }
  };
  probe.decoderReport = id => {
    const record = [...sinks.values()].findLast(record => record.id === id);
    return record && {
      misdecodes: record.misdecodes, decodedBlocks: record.decodedBlocks,
      straddles: record.straddles, minMargin: record.minMargin, lastCarrierPeak: record.lastCarrierPeak,
      minNonStraddleMargin: record.minNonStraddleMargin, levelSpacing: CODE.step,
      referenceUncertaintyMs: 1000 * CODE.windowFrames / context.sampleRate,
    };
  };
  const turnId = url => Number(new URL(url, location.href).pathname.split("/").at(-2));
  const play = HTMLMediaElement.prototype.play;
  HTMLMediaElement.prototype.play = function () {
    if (this.src.includes("/turns/")) {
      const id = turnId(this.src);
      watch(this, id);
      probe.starts.push({id, at: this.currentTime});
    }
    return play.call(this);
  };

  let gate;
  let focusRegistration;
  let currentRegistration;
  let contact = null;
  let source;
  let episode;
  let v61Episode = 0;
  let rtp;
  let rtpGain;
  let rtpContext;
  const v61Source = {};

  // v61 feeds its RMS and endpoint clock here. v62 already has detector edges.
  probe.level = (loud, quiet, handsFree) => {
    if (!handsFree) return;
    if (loud && !v61Episode) {
      v61Episode = performance.now();
      probe.detector("onset", v61Source, v61Episode);
    } else if (!loud && quiet && v61Episode) {
      probe.detector("endpoint", v61Source, v61Episode);
      v61Episode = 0;
    }
  };
  probe.detector = (edge, origin, index) => {
    if (edge === "onset") {
      if (source !== origin) {
        source = origin;
        gate?.bindSource(source);
      }
      episode = index;
    }
    probe.edges.push(edge);
    probe.forward(edge, origin, episode);
  };
  probe.forward = (edge, origin, token) => {
    if (edge === "onset") {
      probe.markPosition();
      gate?.speechStarted(origin, token);
      probe.onsetStops = [...document.querySelectorAll("audio")]
        .filter(audio => audio.src.includes("/turns/"))
        .map(audio => ({id: turnId(audio.src), paused: audio.paused, time: audio.currentTime}));
      for (const state of probe.onsetStops) probe.reset(state.id);
    } else gate?.speechEnded(origin, token);
  };
  probe.oldEndpoint = () => probe.forward("endpoint", {}, episode);
  probe.oldEpisode = () => probe.forward("endpoint", source, "earlier episode");

  function player(url, ended) {
    const audio = document.createElement("audio");
    audio.preload = "auto";
    audio.hidden = true;
    audio.src = url;
    document.body.appendChild(audio);
    const finish = () => ended();
    audio.addEventListener("ended", finish, {once: true});
    let ready;
    if (probe.deferPreparation) {
      probe.deferPreparation = false;
      ready = new Promise(resolve => audio.addEventListener("canplay", resolve, {once: true}));
      audio.load();
    }
    return {
      ready,
      play() {
        audio.muted = false;
        return audio.play();
      },
      stop() {
        audio.muted = true;
        audio.pause();
        audio.currentTime = 0;
        audio.removeEventListener("ended", finish);
      },
    };
  }

  function openGate(registration) {
    gate?.close();
    currentRegistration = registration;
    gate = window.ReplyPlayback?.create({registration, createPlayer: player});
    gate?.setSpeaker(document.getElementById("speaker").getAttribute("aria-pressed") === "true");
    gate?.setHandsFree(document.getElementById("hands-free").getAttribute("aria-pressed") === "true");
    if (contact !== null) gate?.contactStarted(contact);
    if (source) gate?.bindSource(source);
  }

  probe.install = registration => {
    openGate(registration);
    focusRegistration = registration;
    if (!gate) return;
    const talk = document.getElementById("mic");
    function press(event, token) {
      if (event.defaultPrevented && contact === null) {
        contact = token;
        gate.contactStarted(token);
      }
    }
    function release(token) {
      if (contact !== token) return;
      gate.contactEnded(token);
      contact = null;
    }
    document.addEventListener("pointerdown", event => {
      if (event.target === talk && event.isPrimary && event.button === 0) press(event, event.pointerId);
    });
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
      document.addEventListener(type, event => release(event.pointerId));
    }
    document.addEventListener("keydown", event => {
      if (event.target === talk && !event.repeat && ["Enter", " "].includes(event.key)) {
        press(event, event.key);
      }
    });
    document.addEventListener("keyup", event => release(event.key));
    talk.addEventListener("blur", () => {
      if (typeof contact === "string") release(contact);
    });
    document.addEventListener("therapy:hands-free", event => {
      v61Episode = 0;
      gate.setHandsFree(event.detail.enabled);
    });
    document.getElementById("speaker").addEventListener("click", event => {
      gate.setSpeaker(event.currentTarget.getAttribute("aria-pressed") === "true");
    });
    document.addEventListener("click", event => {
      const button = event.target.closest(".msg.assistant button.play-button");
      if (!button) return;
      event.stopImmediatePropagation();
      void gate.play(button.dataset.audioUrl);
    }, true);
    window.Companion.playMessage = reply => {
      const url = reply?.dataset.audioUrl || reply?.querySelector("button.play-button")?.dataset.audioUrl;
      if (!url) return Promise.resolve(false);
      return gate.offer({registration: focusRegistration, id: turnId(url)}, url);
    };
  };

  probe.reconnect = registration => {
    if (!gate) return;
    focusRegistration = currentRegistration;
    openGate(registration);
  };
  probe.auto = (id, {registration = peerConnectionId, rtpOnly = false} = {}) => {
    const url = "/api/sessions/test-session/turns/" + id + "/audio";
    if (gate) return gate.offer({registration, id}, url);
    if (rtpOnly) {
      if (!rtp) probe.prepareRtp();
      rtp.frequency.value = 220 + id * 5;
      rtpGain.gain.value = 1;
      watch(document.getElementById("bot-audio"), id);
    }
  };
  probe.prepareRtp = async (pcm = null) => {
    if (gate) return;
    rtpContext = new AudioContext();
    void rtpContext.resume();
    rtp = rtpContext.createOscillator();
    rtpGain = rtpContext.createGain();
    rtpGain.gain.value = 0;
    const destination = rtpContext.createMediaStreamDestination();
    rtp.connect(rtpGain).connect(destination);
    rtp.start();
    const sender = new window.__AC1_NATIVE_RTC();
    const receiver = new window.__AC1_NATIVE_RTC();
    probe.rtpPeers = [sender, receiver];
    const received = new Promise(resolve => { receiver.ontrack = resolve; });
    const toReceiver = [];
    const toSender = [];
    function candidate(target, pending, event) {
      if (!event.candidate) return;
      if (target.remoteDescription) void target.addIceCandidate(event.candidate);
      else pending.push(event.candidate);
    }
    sender.onicecandidate = event => candidate(receiver, toReceiver, event);
    receiver.onicecandidate = event => candidate(sender, toSender, event);
    sender.addTrack(destination.stream.getAudioTracks()[0], destination.stream);
    await sender.setLocalDescription(await sender.createOffer());
    await receiver.setRemoteDescription(sender.localDescription);
    for (const ice of toReceiver) await receiver.addIceCandidate(ice);
    await receiver.setLocalDescription(await receiver.createAnswer());
    await sender.setRemoteDescription(receiver.localDescription);
    for (const ice of toSender) await sender.addIceCandidate(ice);
    const event = await received;
    const audio = document.getElementById("bot-audio");
    const ready = new Promise(resolve => audio.addEventListener("playing", resolve, {once: true}));
    window.__rtc.latest().ontrack(event);
    await ready;
    watch(audio, 0);
    if (pcm) {
      const clip = rtpContext.createBufferSource();
      clip.buffer = rtpContext.createBuffer(1, pcm.length, 24000);
      clip.buffer.copyToChannel(Float32Array.from(pcm), 0);
      clip.connect(destination);
      probe.playClip = () => clip.start();
    } else {
      rtpGain.gain.value = 1;
    }
  };
  probe.diagnostics = () => ({
    peaks: probe.peaks,
    output: context.state,
    rtpContext: rtpContext?.state,
    audio: [...document.querySelectorAll("audio")].map(audio => ({
      src: audio.src, stream: !!audio.srcObject, paused: audio.paused,
      muted: audio.muted, volume: audio.volume, time: audio.currentTime,
      ready: audio.readyState,
    })),
  });
  probe.clearRtp = () => { if (rtpGain) rtpGain.gain.value = 0; };
  probe.finish = id => {
    const audio = probe.audio(id);
    audio.currentTime = audio.duration - 0.025;
  };
  probe.audio = id => [...document.querySelectorAll("audio")].findLast(el => el.src && turnId(el.src) === id);
  probe.talk = (type, input = "pointer", id = 1) => {
    const mic = document.getElementById("mic");
    const down = type === "down";
    if (down) probe.markPosition();
    if (input === "pointer") {
      mic.dispatchEvent(new PointerEvent("pointer" + type, {
        bubbles: true, cancelable: true, isPrimary: true, button: 0,
        pointerType: "touch", pointerId: id, clientY: 100,
      }));
    } else {
      mic.dispatchEvent(new KeyboardEvent(down ? "keydown" : "keyup", {
        key: input, bubbles: true, cancelable: true,
      }));
    }
  };
})();
