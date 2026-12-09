"""Raw source and RTC browser probe for a nonbinding capture diagnostic."""

from __future__ import annotations

from typing import Final

from tests.utils.source_delivery_witness import SOURCE_DELIVERY_WITNESS_JS

SOURCE_RTC_PROBE: Final[str] = (
    SOURCE_DELIVERY_WITNESS_JS
    + r"""
(() => {
  const RATE = 16000;
  const FRAME = 128;
  const SOURCE_BUFFER_SAMPLES = 160;
  const MAX_INSERT_BUFFERS = 2;
  const ANCHOR_SAMPLES = 320;
  const GAP_SAMPLES = 1600;
  const QUIET_SAMPLES = 4096;
  const MAX_CLIP_CHARS = 4 * 1024 * 1024;
  const MAX_MONITOR_MESSAGES = 4096;
  const MAX_MONITOR_SAMPLES = 256000;
  const MAX_ERRORS = 32;
  const MAX_RTC_RECORDS = 64;
  const NativeAudioContext = window.AudioContext || window.webkitAudioContext;
  const NativeAudioWorkletNode = window.AudioWorkletNode;
  const NativeInt16Array = window.Int16Array;
  const NativeUint8Array = window.Uint8Array;
  const NativePointerEvent = window.PointerEvent;
  const NativePeerConnection = window.RTCPeerConnection;
  const nativeBtoa = window.btoa.bind(window);
  const mediaDevices = navigator.mediaDevices;
  if (!NativeAudioContext || !NativeAudioWorkletNode || !NativePeerConnection
      || !NativePointerEvent || !mediaDevices?.getUserMedia) {
    throw new Error("native capture source APIs are unavailable");
  }
  const nativeGetUserMedia = mediaDevices.getUserMedia;

  const probe = {
    sourceStartFrame: null,
    preparation: { done: false, error: null, result: null },
    scenario: {
      started: false,
      sourceAStarted: false,
      sourceBScheduled: false,
      sourceBEnded: false,
      releaseBoundary: null,
      monitorSamplesAtRelease: null,
      pointerReleased: false,
      error: null,
    },
    // Kept beside the monitor, not in it: the persisted monitor schema is registered.
    monitorBreak: { longestPartialMatch: 0, longestPartialBrokeAt: null },
    monitor: {
      chunks: 0,
      samples: 0,
      anchorAt: null,
      fullMatchAt: null,
      fullMatchCompletedAt: null,
      inserts: [],
      tailQuietSamples: 0,
      drainComplete: false,
      gapSamples: GAP_SAMPLES,
      silenceWitnessed: false,
      preStartQuietSamples: 0,
    },
    capture: {
      mediaRequests: 0,
      mediaResolved: 0,
      liveAudioTracks: 0,
      trackReadyState: null,
      trackEnabled: null,
      contextStates: [],
    },
    overflow: {
      monitorMessages: 0, monitorSamples: 0, errors: 0, peers: 0, channels: 0,
    },
    peers: [],
    channels: [],
    sourceReleasePointerUps: 0,
    errors: [],
  };
  window.__ac1Probe = probe;

  let sourceContext = null;
  let monitorContext = null;
  let destination = null;
  let monitorSource = null;
  let monitorNode = null;
  let monitorGain = null;
  let silentDriver = null;
  let silentGain = null;
  let sourceA = null;
  let sourceB = null;
  let expectedA = null;
  let expectedB = null;
  let expectedSource = null;
  let expectedPrefix = null;
  let anchorExpected = null;
  let anchorPrefix = null;
  let anchorMatched = 0;
  let monitorRecent = null;
  let monitorPcm = null;
  let monitorPcmWritten = 0;
  let matched = 0;
  let insertZeros = 0;
  let insertedSamples = 0;
  let releaseTarget = null;
  let cleaned = false;
  let preparationStarted = false;
  let moduleUrl = null;
  let preStartZeroRun = 0;
  let monitorStartSamples = null;
  let monitorSamplesAtError = null;
  let resolveSourceSilence = null;
  let sourceSilence = null;
  let sourceDeliveryWitness = null;
  const peers = [];

  const recordError = (error) => {
    if (probe.errors.length >= MAX_ERRORS) {
      probe.overflow.errors += 1;
      probe.scenario.error = "source_observation_overflow";
      return;
    }
    const errorType = typeof error?.name === "string"
      ? error.name.slice(0, 128)
      : "Error";
    probe.errors.push({ code: "browser_error", error_type: errorType });
  };
  const markOverflow = (key, amount = 1) => {
    probe.overflow[key] += amount;
    probe.scenario.error = "source_observation_overflow";
  };
  const overflowError = () => {
    const error = new Error("source observation capacity exceeded");
    error.code = "source_observation_overflow";
    return error;
  };
  window.addEventListener("error", (event) => recordError(event.error));
  window.addEventListener("unhandledrejection", (event) => recordError(event.reason));

  const prefixFor = (samples) => {
    const prefix = new Uint32Array(samples.length);
    for (let index = 1, size = 0; index < samples.length; index += 1) {
      while (size > 0 && samples[index] !== samples[size]) size = prefix[size - 1];
      if (samples[index] === samples[size]) size += 1;
      prefix[index] = size;
    }
    return prefix;
  };
  const quantize = (samples, length) => {
    const result = new NativeInt16Array(length);
    for (let index = 0; index < samples.length; index += 1) {
      const sample = Math.max(-1, Math.min(1, samples[index]));
      result[index] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
    }
    return result;
  };
  const encode = (samples) => {
    const bytes = new NativeUint8Array(
      samples.buffer, samples.byteOffset, samples.byteLength,
    );
    let binary = "";
    for (let index = 0; index < bytes.length; index += 1) {
      binary += String.fromCharCode(bytes[index]);
    }
    return nativeBtoa(binary);
  };
  const decode = async (encoded) => {
    if (typeof encoded !== "string" || encoded.length === 0
        || encoded.length > MAX_CLIP_CHARS) {
      throw new Error("invalid source clip boundary");
    }
    const binary = atob(encoded);
    if (binary.length === 0 || binary.length > MAX_CLIP_CHARS) {
      throw new Error("invalid source clip size");
    }
    const bytes = NativeUint8Array.from(binary, (value) => value.charCodeAt(0));
    return sourceContext.decodeAudioData(bytes.buffer);
  };
  const padded = (decoded) => {
    const length = Math.ceil(decoded.length / FRAME) * FRAME;
    const buffer = sourceContext.createBuffer(1, length, RATE);
    buffer.copyToChannel(decoded.getChannelData(0), 0);
    return { buffer, samples: quantize(buffer.getChannelData(0), length) };
  };
  const updateCapture = () => {
    const track = destination?.stream?.getAudioTracks?.()[0] || null;
    probe.capture.liveAudioTracks = track?.readyState === "live" ? 1 : 0;
    probe.capture.trackReadyState = track?.readyState ?? null;
    probe.capture.trackEnabled = track?.enabled ?? null;
    probe.capture.contextStates = [
      sourceContext?.state ?? null,
      monitorContext?.state ?? null,
    ];
  };
  // The stimulus's end in monitor samples, by the AC-1 probe's rule: where the
  // insert-tolerant full match completed, else the exact anchor's nominal end.
  const releaseBasis = () => {
    if (probe.monitor.fullMatchCompletedAt !== null) {
      return {
        end: probe.monitor.fullMatchCompletedAt,
        boundary: probe.monitor.anchorAt === null
          ? "monitor_count_drain_tolerant"
          : "monitor_count_drain",
      };
    }
    if (probe.monitor.anchorAt !== null) {
      return {
        end: probe.monitor.anchorAt + expectedSource.length,
        boundary: "monitor_count_drain",
      };
    }
    return null;
  };
  const maybeRelease = () => {
    if (probe.scenario.pointerReleased || !releaseTarget) return;
    if (!probe.scenario.sourceBEnded || probe.scenario.error === "monitor_unmatched") return;
    const basis = releaseBasis();
    if (basis === null) {
      // Neither match two drains past the stimulus's length: the monitor cannot time it.
      if (probe.scenario.error === null && probe.monitor.samples
          >= monitorStartSamples + expectedSource.length + 2 * QUIET_SAMPLES) {
        probe.scenario.error = "monitor_unmatched";
        monitorSamplesAtError = probe.monitor.samples;
      }
      return;
    }
    if (probe.monitor.samples < basis.end + QUIET_SAMPLES) return;
    probe.scenario.pointerReleased = true;
    probe.scenario.releaseBoundary = basis.boundary;
    probe.scenario.monitorSamplesAtRelease = probe.monitor.samples;
    releaseTarget.dispatchEvent(new NativePointerEvent("pointerup", {
      bubbles: true,
      cancelable: true,
      pointerId: 71,
      pointerType: "mouse",
      isPrimary: true,
      button: 0,
      buttons: 0,
    }));
  };
  const advanceMonitorMatch = (sample) => {
    while (matched > 0 && sample !== expectedSource[matched]) {
      if (matched === probe.monitorBreak.longestPartialMatch) {
        probe.monitorBreak.longestPartialBrokeAt = {
          expectedIndex: matched,
          monitorSample: probe.monitor.samples,
          got: sample,
          expected: expectedSource[matched],
        };
      }
      matched = expectedPrefix[matched - 1];
    }
    if (matched === 0) {
      // A match restarted from nothing owns none of the inserts seen before it.
      insertedSamples = 0;
      probe.monitor.inserts.length = 0;
    }
    if (sample === expectedSource[matched]) matched += 1;
    probe.monitorBreak.longestPartialMatch = Math.max(
      probe.monitorBreak.longestPartialMatch, matched,
    );
    if (matched !== expectedSource.length) return false;
    probe.monitor.fullMatchAt = probe.monitor.samples
      - expectedSource.length - insertedSamples;
    probe.monitor.fullMatchCompletedAt = probe.monitor.samples;
    matched = expectedPrefix[matched - 1];
    return true;
  };
  const noteMonitorChunk = (chunk) => {
    probe.monitor.chunks += 1;
    if (probe.monitor.chunks > MAX_MONITOR_MESSAGES) {
      markOverflow("monitorMessages");
      return;
    }
    if (probe.monitor.samples + chunk.length > MAX_MONITOR_SAMPLES) {
      markOverflow("monitorSamples", chunk.length);
      return;
    }
    for (const sample of chunk) {
      probe.monitor.samples += 1;
      if (!probe.scenario.started) {
        preStartZeroRun = sample === 0 ? preStartZeroRun + 1 : 0;
        probe.monitor.preStartQuietSamples = Math.max(
          probe.monitor.preStartQuietSamples, preStartZeroRun,
        );
        if (!probe.monitor.silenceWitnessed
            && probe.monitor.preStartQuietSamples >= GAP_SAMPLES) {
          probe.monitor.silenceWitnessed = true;
          resolveSourceSilence?.();
        }
        continue;
      }
      const monitorIndex = probe.monitor.samples - 1;
      monitorRecent[monitorIndex % monitorRecent.length] = sample;
      if (probe.monitor.anchorAt === null) {
        while (anchorMatched > 0 && sample !== anchorExpected[anchorMatched]) {
          anchorMatched = anchorPrefix[anchorMatched - 1];
        }
        if (sample === anchorExpected[anchorMatched]) anchorMatched += 1;
        if (anchorMatched === anchorExpected.length) {
          probe.monitor.anchorAt = probe.monitor.samples
            - ANCHOR_SAMPLES - expectedSource.findIndex((value) => value !== 0);
          monitorPcm = new NativeInt16Array(expectedSource.length + QUIET_SAMPLES);
          const backfillEnd = Math.min(
            probe.monitor.samples,
            probe.monitor.anchorAt + monitorPcm.length,
          );
          for (let index = probe.monitor.anchorAt; index < backfillEnd; index += 1) {
            monitorPcm[index - probe.monitor.anchorAt] = (
              monitorRecent[index % monitorRecent.length]
            );
          }
          monitorPcmWritten = backfillEnd - probe.monitor.anchorAt;
        }
      } else if (monitorIndex < probe.monitor.anchorAt + monitorPcm.length) {
        monitorPcm[monitorIndex - probe.monitor.anchorAt] = sample;
        monitorPcmWritten = Math.max(
          monitorPcmWritten, monitorIndex - probe.monitor.anchorAt + 1,
        );
      }
      const wasFullMatched = probe.monitor.fullMatchAt !== null;
      if (!wasFullMatched) {
        // Chromium may insert one or two 10 ms zero buffers (spec Decisions 2026-10-27).
        if (matched > 0 && sample === 0 && expectedSource[matched] !== 0
            && insertZeros < MAX_INSERT_BUFFERS * SOURCE_BUFFER_SAMPLES) {
          insertZeros += 1;
          maybeRelease();
          continue;
        }
        if (insertZeros > 0) {
          const held = insertZeros;
          insertZeros = 0;
          if (held <= MAX_INSERT_BUFFERS * SOURCE_BUFFER_SAMPLES
              && held % SOURCE_BUFFER_SAMPLES === 0
              && sample === expectedSource[matched]) {
            probe.monitor.inserts.push({
              buffers: held / SOURCE_BUFFER_SAMPLES,
              at: matched,
            });
            insertedSamples += held;
          } else {
            let completed = false;
            for (let index = 0; index < held; index += 1) {
              if (advanceMonitorMatch(0)) {
                completed = true;
                break;
              }
            }
            if (completed) {
              maybeRelease();
              continue;
            }
          }
        }
        advanceMonitorMatch(sample);
      } else {
        probe.monitor.tailQuietSamples = Math.abs(sample) <= 2
          ? probe.monitor.tailQuietSamples + 1
          : 0;
        probe.monitor.drainComplete = probe.monitor.tailQuietSamples >= QUIET_SAMPLES;
      }
      maybeRelease();
    }
  };

  mediaDevices.getUserMedia = async () => {
    probe.capture.mediaRequests += 1;
    if (!destination) throw new Error("source stream is not prepared");
    probe.capture.mediaResolved += 1;
    updateCapture();
    return destination.stream;
  };

  window.RTCPeerConnection = new Proxy(NativePeerConnection, {
    construct(target, args) {
      if (peers.length >= MAX_RTC_RECORDS) {
        markOverflow("peers");
        throw overflowError();
      }
      const configuration = { ...(args[0] || {}), iceTransportPolicy: "relay" };
      const peer = Reflect.construct(target, [configuration, ...args.slice(1)], target);
      peers.push(peer);
      if (probe.peers.length < MAX_RTC_RECORDS) {
        probe.peers.push({ iceTransportPolicy: peer.getConfiguration().iceTransportPolicy });
      } else {
        markOverflow("peers");
      }
      const createDataChannel = peer.createDataChannel.bind(peer);
      peer.createDataChannel = (...channelArgs) => {
        if (probe.channels.length >= MAX_RTC_RECORDS) {
          markOverflow("channels");
          throw overflowError();
        }
        const channel = createDataChannel(...channelArgs);
        const record = { ordered: channel.ordered, opened: false };
        if (probe.channels.length < MAX_RTC_RECORDS) probe.channels.push(record);
        else markOverflow("channels");
        channel.addEventListener("open", () => { record.opened = true; });
        return channel;
      };
      return peer;
    },
  });

  const prepare = async (clips) => {
    if (preparationStarted) throw new Error("source preparation already attempted");
    preparationStarted = true;
    if (!Array.isArray(clips) || clips.length !== 2) {
      throw new Error("exactly two source clips are required");
    }
    sourceSilence = new Promise((resolve) => { resolveSourceSilence = resolve; });
    sourceContext = new NativeAudioContext({ sampleRate: RATE });
    monitorContext = new NativeAudioContext({ sampleRate: RATE });
    await Promise.all([sourceContext.resume(), monitorContext.resume()]);
    destination = sourceContext.createMediaStreamDestination();

    const monitorCode = `
      class SourceMonitor extends AudioWorkletProcessor {
        process(inputs) {
          const channel = inputs[0] && inputs[0][0];
          if (channel && channel.length) {
            const values = new Int16Array(channel.length);
            for (let index = 0; index < channel.length; index += 1) {
              const sample = Math.max(-1, Math.min(1, channel[index]));
              values[index] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
            }
            this.port.postMessage(values, [values.buffer]);
          }
          return true;
        }
      }
      registerProcessor("native-source-monitor", SourceMonitor);
    `;
    moduleUrl = URL.createObjectURL(
      new Blob([monitorCode], { type: "text/javascript" }),
    );
    await monitorContext.audioWorklet.addModule(moduleUrl);
    URL.revokeObjectURL(moduleUrl);
    moduleUrl = null;
    monitorSource = monitorContext.createMediaStreamSource(destination.stream);
    monitorNode = new NativeAudioWorkletNode(monitorContext, "native-source-monitor");
    monitorGain = monitorContext.createGain();
    monitorGain.gain.value = 0;
    monitorSource.connect(monitorNode).connect(monitorGain).connect(
      monitorContext.destination,
    );
    monitorNode.port.onmessage = (event) => {
      if (event.data instanceof NativeInt16Array) noteMonitorChunk(event.data);
    };

    const decoded = await Promise.all(clips.map(decode));
    const first = padded(decoded[0]);
    const second = padded(decoded[1]);
    expectedA = first.samples;
    expectedB = second.samples;
    expectedSource = new NativeInt16Array(
      expectedA.length + GAP_SAMPLES + expectedB.length,
    );
    expectedSource.set(expectedA, 0);
    expectedSource.set(expectedB, expectedA.length + GAP_SAMPLES);
    expectedPrefix = prefixFor(expectedSource);
    const firstNonzero = expectedSource.findIndex((sample) => sample !== 0);
    if (firstNonzero < 0 || firstNonzero + ANCHOR_SAMPLES > expectedSource.length) {
      throw new Error("source monitor anchor is unavailable");
    }
    anchorExpected = expectedSource.slice(firstNonzero, firstNonzero + ANCHOR_SAMPLES);
    anchorPrefix = prefixFor(anchorExpected);
    const monitorWindowSamples = expectedSource.length + QUIET_SAMPLES;
    if (monitorWindowSamples > MAX_MONITOR_SAMPLES) {
      throw new Error("source monitor PCM window exceeds its fixed bound");
    }
    monitorRecent = new NativeInt16Array(monitorWindowSamples);

    sourceA = sourceContext.createBufferSource();
    sourceA.buffer = first.buffer;
    sourceA.connect(destination);
    sourceB = sourceContext.createBufferSource();
    sourceB.buffer = second.buffer;
    sourceB.connect(destination);
    sourceB.onended = () => {
      probe.scenario.sourceBEnded = true;
      maybeRelease();
    };
    silentDriver = sourceContext.createConstantSource();
    silentGain = sourceContext.createGain();
    silentGain.gain.value = 0;
    silentDriver.connect(silentGain).connect(destination);
    silentDriver.start();
    sourceDeliveryWitness = installSourceDeliveryWitness(
      sourceContext, silentGain, NativeAudioWorkletNode,
    );
    window.__sourceDeliveryWitness = () => sourceDeliveryWitness.snapshot();
    await sourceDeliveryWitness.ready;
    let readinessTimer = null;
    try {
      const readinessDeadline = new Promise((_, reject) => {
        readinessTimer = setTimeout(
          () => reject(new Error("source monitor readiness deadline")),
          5000,
        );
      });
      await Promise.race([sourceSilence, readinessDeadline]);
    } finally {
      if (readinessTimer !== null) clearTimeout(readinessTimer);
    }
    updateCapture();
    return {
      sourceRate: sourceContext.sampleRate,
      monitorRate: monitorContext.sampleRate,
      aSamples: expectedA.length,
      bSamples: expectedB.length,
      gapSamples: GAP_SAMPLES,
      expectedSamples: expectedSource.length,
    };
  };

  window.__nativeCapturePrepare = async (clips) => {
    try {
      const result = await prepare(clips);
      probe.preparation.result = result;
    } catch (error) {
      probe.preparation.error = {
        code: "source_prepare_failed",
        error_type: typeof error?.name === "string"
          ? error.name.slice(0, 128)
          : "Error",
      };
    } finally {
      probe.preparation.done = true;
    }
    return probe.preparation;
  };

  window.__nativeCaptureStart = () => {
    if (!probe.preparation.done || probe.preparation.error || !expectedSource) {
      throw new Error("source preparation is unavailable");
    }
    if (probe.scenario.started) throw new Error("source already started");
    releaseTarget = document.createElement("button");
    releaseTarget.hidden = true;
    releaseTarget.addEventListener("pointerup", () => {
      probe.sourceReleasePointerUps += 1;
    });
    document.body.appendChild(releaseTarget);
    probe.scenario.started = true;
    monitorStartSamples = probe.monitor.samples;
    const startAt = sourceContext.currentTime;
    probe.sourceStartFrame = Math.round(startAt * RATE);
    sourceA.start(startAt);
    probe.scenario.sourceAStarted = true;
    sourceB.start(startAt + expectedA.length / RATE + GAP_SAMPLES / RATE);
    probe.scenario.sourceBScheduled = true;
  };

  window.__nativeCaptureSourceAudio = () => ({
    a: encode(expectedA),
    b: encode(expectedB),
    expected: encode(expectedSource),
    aSamples: expectedA.length,
    bSamples: expectedB.length,
    gapSamples: GAP_SAMPLES,
    expectedSamples: expectedSource.length,
  });

  window.__nativeCaptureMonitorPcm = () => monitorPcm === null
    ? null
    : encode(monitorPcm.subarray(0, monitorPcmWritten));

  window.__nativeCaptureSnapshot = () => {
    updateCapture();
    return {
      sourceStartFrame: probe.sourceStartFrame,
      preparation: probe.preparation,
      scenario: probe.scenario,
      monitorBreak: probe.monitorBreak,
      monitorSamplesAtStart: monitorStartSamples,
      monitorSamplesAtError,
      monitor: probe.monitor,
      capture: probe.capture,
      overflow: probe.overflow,
      sourceReleasePointerUps: probe.sourceReleasePointerUps,
      peers: probe.peers.length,
      channels: probe.channels.length,
      rtc: {
        peerCount: probe.peers.length,
        channelCount: probe.channels.length,
        relayPolicyCount: probe.peers.filter(
          (peer) => peer.iceTransportPolicy === "relay",
        ).length,
        openChannelCount: probe.channels.filter((channel) => channel.opened).length,
      },
      errorCount: probe.errors.length,
    };
  };

  window.__nativeCaptureCleanup = async () => {
    if (cleaned) {
      updateCapture();
      return {
        sourcesStopped: 0, tracksStopped: 0, contextsClosed: 0,
        peersClosed: 0, restored: true, errors: 0,
      };
    }
    cleaned = true;
    const result = {
      sourcesStopped: 0,
      tracksStopped: 0,
      contextsClosed: 0,
      peersClosed: 0,
      restored: false,
      errors: 0,
    };
    for (const source of [sourceA, sourceB]) {
      if (!source) continue;
      try { source.stop(); }
      catch (error) { if (error?.name !== "InvalidStateError") result.errors += 1; }
      result.sourcesStopped += 1;
      try { source.disconnect(); } catch { result.errors += 1; }
    }
    for (const node of [silentDriver, silentGain, monitorSource, monitorNode, monitorGain]) {
      if (!node) continue;
      try {
        if (node === silentDriver) node.stop();
        node.disconnect();
      } catch (error) {
        if (error?.name !== "InvalidStateError") result.errors += 1;
      }
    }
    const track = destination?.stream?.getAudioTracks?.()[0] || null;
    if (track) {
      try { track.stop(); result.tracksStopped += 1; }
      catch { result.errors += 1; }
    }
    for (const context of [sourceContext, monitorContext]) {
      if (!context) continue;
      try {
        if (context.state !== "closed") await context.close();
        result.contextsClosed += 1;
      } catch { result.errors += 1; }
    }
    for (const peer of peers) {
      try { peer.close(); result.peersClosed += 1; }
      catch { result.errors += 1; }
    }
    if (releaseTarget) {
      try { releaseTarget.remove(); } catch { result.errors += 1; }
    }
    if (moduleUrl) {
      try { URL.revokeObjectURL(moduleUrl); } catch { result.errors += 1; }
      moduleUrl = null;
    }
    mediaDevices.getUserMedia = nativeGetUserMedia;
    window.RTCPeerConnection = NativePeerConnection;
    result.restored = true;
    updateCapture();
    return result;
  };

  window.__nativeCaptureProbeInstalled = true;
})();
"""
)
