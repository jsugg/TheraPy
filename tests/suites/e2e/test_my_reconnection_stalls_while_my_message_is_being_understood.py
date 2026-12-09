"""Reproduce control-plane starvation while a real spoken turn is in flight."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Literal, Protocol, TypedDict, cast
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import (
    Browser,
    BrowserContext,
    Page,
    expect,
)
from playwright.sync_api import (
    TimeoutError as PlaywrightTimeoutError,
)

# AC-3 gates its ordering scenario and its network-flap scenario with the same
# notion of "this transcript is this utterance" — see the module for the
# owner's 2026-08-14 ruling that put word accuracy outside this AC.
from tests.suites.e2e.test_voice_real_pipeline import TRAILING_SILENCE_SAMPLES
from tests.suites.e2e.transcript_identity import identity_scores, is_the_utterance
from tests.suites.e2e.voice_helpers import (
    V62_CAPTURE_PROBE,
    assert_v62_capture_probe_clean,
)
from tests.utils.server_events import ServerEvent, ServerEventCursor

pytestmark = pytest.mark.e2e

CONNECT_CEILING_MS = 60_000
INFERENCE_CEILING_MS = 90_000
HOLD_MS = 3_400

type _ControlOperation = Literal["network_flap", "conversation_create"]


@dataclass(frozen=True)
class _Segments:
    condition: str
    operation: _ControlOperation
    browser_peer: int
    pc_id: str
    offer_url: str
    offer_session_id: str | None
    session_id: str | None
    resumed: bool | None
    create_to_first_relay_ms: float | None
    create_to_offer_post_ms: float
    offer_post_to_offer_answer_ms: float
    negotiate_to_ice_connected_ms: float
    ice_connected_to_dc_open_ms: float
    dc_open_to_listening_ms: float
    # Diagnostic: splits server/transport delay from client handling of `listening`.
    dc_open_to_control_ready_ms: float | None = None


@dataclass(frozen=True)
class _Budgets:
    create_to_offer_post_ms: float
    offer_post_to_offer_answer_ms: float
    negotiate_to_ice_connected_ms: float
    ice_connected_to_dc_open_ms: float
    dc_open_to_listening_ms: float
    server_connected_to_first_send_ms: float


class _LoadedSegmentGate(TypedDict):
    failure_name: str
    segment: str
    window_kind: Literal["STT", "LLM"]
    measured_ms: float | None
    gate_ms: float
    reddening_value: str
    failure: str | None
    passed: bool


@dataclass(frozen=True)
class _PressCapture:
    press_to_audio_captured_ms: float
    pcm_samples: int
    status_states: tuple[str | None, ...]


class _PointerDispatcher(Protocol):
    def dispatch_event(
        self,
        event_type: str,
        event_init: dict[str, object],
        *,
        timeout: float | None = None,
    ) -> None: ...


# Decision 2026-10-11 AC-12 loaded gates: every loaded gate equals its idle gate.
_IDLE_BUDGETS = _Budgets(1_500, 500, 500, 500, 500, 500)
_MEASURED_MARKS = (
    "create",
    "offer_post",
    "offer_answer",
    "negotiate",
    "ice_connected",
    "dc_open",
    "listening",
)
_CONTROL_OPERATIONS: dict[_ControlOperation, frozenset[str]] = {
    "network_flap": frozenset(
        {
            "connection_connected",
            "ice_connected",
            "data_channel_open",
            "first_data_channel_send",
        }
    ),
    "conversation_create": frozenset(
        {
            "conversation_create",
            "connection_connected",
            "ice_connected",
            "data_channel_open",
            "first_data_channel_send",
        }
    ),
}
_CONTROL_OUTCOMES: dict[str, frozenset[str]] = {
    "conversation_create": frozenset({"targeted"}),
    "connection_connected": frozenset({"connected"}),
    "ice_connected": frozenset({"connected", "completed"}),
    "data_channel_open": frozenset({"open"}),
    "first_data_channel_send": frozenset({"written"}),
}

AC12_CONTROL_MEASUREMENT_INSTRUMENT = """
(() => {
  window.__measurements = [];
  window.__activeMeasurement = { label: 'setup' };
  window.__peers = [];
  window.__received = [];
  window.__sent = [];
  window.__parseErrors = [];
  window.__operationErrors = [];
  window.__voice = [];
  window.__pressCaptures = [];
  window.__micLoop = {
    monitoring: false,
    state: 'unknown',
    samples: 0,
    peak: 0,
    speechTransitions: 0,
    quietTransitions: 0,
    quietSamples: 0,
    pcmSamples: 0,
  };
  let peerSequence = 0;
  let messageSequence = 0;
  let sentSequence = 0;
  let armedControlOperation = null;
  let armedReconnectOnTurnEnd = null;

  const mark = (measurement, key) => {
    if (measurement && measurement[key] === undefined) {
      measurement[key] = performance.now();
    }
  };
  const isMeasurementPeer = (peer) => Boolean(
    peer
    && peer.__measurement
    && peer.__measurement.browser_peer === peer.__testPeer
  );
  const markPeer = (peer, key) => {
    if (isMeasurementPeer(peer)) mark(peer.__measurement, key);
  };
  const markListening = (peer) => {
    if (!isMeasurementPeer(peer)) return;
    const measurement = peer.__measurement;
    if (
      measurement.deferListeningUntilDataChannelOpen
      && measurement.dc_open === undefined
    ) {
      return;
    }
    mark(measurement, 'listening');
  };
  const currentPeer = () => window.__peers[window.__peers.length - 1];
  const recentMessages = (since) => {
    const peer = currentPeer();
    if (!peer) return [];
    return window.__received.filter(
      (entry) => entry.peer === peer.__testPeer && entry.sequence > since
    );
  };

  const observePcm = (pcm, length = pcm.length, capturing = true) => {
    const pressed = window.__pressCaptures.at(-1);
    if (capturing && pressed && pressed.audio_captured === null) {
      pressed.audio_captured = performance.now();
      pressed.pcm_samples = length;
    }
    let peak = 0;
    for (const sample of pcm) peak = Math.max(peak, Math.abs(sample));
    const next = peak >= 655
      ? 'speech'
      : peak <= 65 ? 'quiet' : window.__micLoop.state;
    window.__micLoop.samples += 1;
    window.__micLoop.pcmSamples += length;
    window.__micLoop.peak = peak;
    // Silence as a run length in samples, so a threshold can be stated in
    // seconds: capture is PCM at the capture rate, so a batch's length is
    // its own duration. Any speech batch resets it.
    if (peak >= 655) window.__micLoop.quietSamples = 0;
    else if (peak <= 65) window.__micLoop.quietSamples += length;
    if (next === 'unknown' || next === window.__micLoop.state) return;
    window.__micLoop.state = next;
    if (next === 'speech') window.__micLoop.speechTransitions += 1;
    if (next === 'quiet') window.__micLoop.quietTransitions += 1;
  };
  const NativeAudioWorkletNode = window.AudioWorkletNode;
  window.AudioWorkletNode = class extends NativeAudioWorkletNode {
    constructor(...args) {
      super(...args);
      if (args[1] !== 'mic-capture') return;
      window.__micLoop.monitoring = true;
      this.port.addEventListener('message', (event) => {
        if (event.data instanceof Int16Array) observePcm(event.data);
      });
      this.port.start();
    }
  };
  // The track-processor producer: the same batches, from its worker.
  window.Worker = new Proxy(window.Worker, {
    construct(target, args) {
      const worker = Reflect.construct(target, args, target);
      const url = String(args[0] ?? '');
      // v62's worker posts no live PCM, only finished turns: its live PCM comes below.
      if (!url.includes('mic-capture-worker.js') || url.includes('/capture-v62/')) return worker;
      window.__micLoop.monitoring = true;
      worker.addEventListener('message', (event) => {
        if (event.data?.pcm instanceof Int16Array) observePcm(event.data.pcm);
      });
      return worker;
    },
  });
  // capture-v62: the batches its worker reads, counted at the 16 kHz capture rate.
  // It reads whether or not anything is pressed, so a press's capture is the first
  // batch after its gesture started (armed and promoted), as v61's was the first
  // batch after its capture started.
  window.__v62CaptureObservePcm = true;
  let v62Scaled = 0;
  (window.__v62CaptureListeners ||= []).push((record) => {
    if (record.kind === 'pcm') {
      window.__micLoop.monitoring = true;
      v62Scaled += record.pcm.length * 16000;
      const length = Math.floor(v62Scaled / record.rate);
      v62Scaled -= length * record.rate;
      observePcm(record.pcm, length, window.__pressCaptures.at(-1)?.v62_started === true);
    } else if (record.kind === 'start') {
      const pressed = window.__pressCaptures.at(-1);
      if (pressed) pressed.v62_started = true;
      window.__voice.push(['start', record.mode, record.at]);
    } else if (record.kind === 'end') {
      window.__voice.push(['end', record.cancelled, record.at]);
    }
  });

  window.__messageCursor = () => messageSequence;
  window.__sentCursor = () => sentSequence;
  window.__currentPeerHasSession = () => {
    const peer = currentPeer();
    return Boolean(
      peer && window.__received.some(
        (entry) => entry.peer === peer.__testPeer && entry.message.type === 'session'
      )
    );
  };
  window.__currentPeerIsQuiescent = () => {
    const peer = currentPeer();
    if (!peer) return false;
    const messages = window.__received.filter(
      (entry) => entry.peer === peer.__testPeer
    );
    const hasControlReadiness = messages.some(
      (entry) => ['control_ready', 'session'].includes(entry.message.type)
    );
    const busy = messages.some(
      (entry) =>
        (entry.message.type === 'presence' &&
          ['thinking', 'speaking'].includes(entry.message.state)) ||
        (entry.message.type === 'turn' &&
          ['received', 'transcribing', 'answering'].includes(entry.message.state))
    );
    return hasControlReadiness && !busy;
  };
  window.__turnIsInFlight = (since) => {
    const messages = recentMessages(since);
    // findLast, not find. A held press can be endpointed more than once, and
    // then the stream carries `thinking`/`transcribing`, a `listening` as that
    // segment closes, and a second `thinking`/`transcribing` for the segment
    // still being worked on. Anchored to the first pair, the `listening`
    // between them reads as the work ending and this returns false for the rest
    // of the run, while the LLM is demonstrably still streaming. Anchored to the
    // latest pair, a superseded `listening` cannot poison a window that has
    // since reopened.
    const thinking = messages.findLast(
      (entry) => entry.message.type === 'presence' && entry.message.state === 'thinking'
    );
    const transcribing = messages.findLast(
      (entry) => entry.message.type === 'turn' && entry.message.state === 'transcribing'
    );
    if (!thinking || !transcribing) return false;
    const confirmedAt = Math.max(thinking.sequence, transcribing.sequence);
    return !messages.some(
      (entry) => entry.sequence > confirmedAt && (
        (entry.message.type === 'presence' &&
          ['speaking', 'listening'].includes(entry.message.state)) ||
        (entry.message.type === 'turn' && entry.message.state === 'failed')
      )
    );
  };
  window.__beginReconnect = (label, requireLoad, since) => {
    if (requireLoad && !window.__turnIsInFlight(since)) {
      throw new Error('the confirmed STT+LLM workload ended before reconnect');
    }
    const peer = currentPeer();
    if (!peer || peer.connectionState !== 'connected') {
      throw new Error('there is no connected peer to reconnect');
    }
    const measurement = { label, create: performance.now() };
    window.__measurements.push(measurement);
    window.__activeMeasurement = measurement;
    peer.close();
    return measurement.create;
  };
  // Durable acceptance can answer within the tens of ms a poll-then-close
  // takes, and an answered turn is rightly never replayed. Closing in the same
  // task that hands the channel the turn's end leaves no time for any answer.
  window.__armReconnectOnCompletedTurnEnd = (label) => {
    if (armedReconnectOnTurnEnd !== null) {
      throw new Error('a reconnect on the next completed turn end is already armed');
    }
    armedReconnectOnTurnEnd = { label };
  };
  const reconnectIfArmedTurnEnded = (peer, message) => {
    if (
      armedReconnectOnTurnEnd === null
      || message?.type !== 'audio_turn'
      || message.phase !== 'end'
      || peer !== currentPeer()
      || !window.__sent.some(
        (entry) => entry.peer === peer.__testPeer
          && entry.message.turn_id === message.turn_id
          && entry.message.phase === 'chunk'
          && entry.message.pcm_bytes > 0
      )
    ) return;
    const { label } = armedReconnectOnTurnEnd;
    armedReconnectOnTurnEnd = null;
    try {
      window.__beginReconnect(label, false, 0);
    } catch (error) {
      window.__operationErrors.push(String(error));
    }
  };
  const beginControlOperation = ({
    label,
    operation,
    requireLoad,
    since,
    fireWhen,
  }) => {
    if (requireLoad && !window.__turnIsInFlight(since)) {
      throw new Error('the confirmed STT+LLM workload ended before the control action');
    }
    const peer = currentPeer();
    if (
      operation === 'network_flap'
      && (!peer || peer.connectionState !== 'connected')
    ) {
      throw new Error('there is no connected peer for the control action');
    }
    if (operation === 'conversation_create' && peer) {
      throw new Error('the conversation-create control actor already owns a peer');
    }
    const measurement = {
      label,
      operation,
      create: performance.now(),
      trigger_peer: peer ? peer.__testPeer : null,
      trigger_state: 'fired',
      deferListeningUntilDataChannelOpen: fireWhen === 'manual',
    };
    window.__measurements.push(measurement);
    window.__activeMeasurement = measurement;
    if (operation === 'network_flap') {
      peer.close();
    } else if (operation === 'conversation_create') {
      const control = document.getElementById('session-new');
      if (!control) throw new Error('the shipped new-conversation control is absent');
      control.click();
    } else {
      throw new Error(`unknown control operation: ${operation}`);
    }
  };
  window.__runControlOperation = (details) => beginControlOperation({
    ...details,
    requireLoad: false,
  });
  window.__armControlOperation = (details) => {
    if (armedControlOperation !== null) {
      throw new Error('a loaded control operation is already armed');
    }
    armedControlOperation = {
      ...details,
      requireLoad: true,
      trigger_state: 'armed',
    };
  };
  window.__armLLMControlOperation = (details) => {
    if (armedControlOperation !== null) {
      throw new Error('a loaded control operation is already armed');
    }
    armedControlOperation = {
      ...details,
      requireLoad: false,
      fireWhen: 'manual',
      trigger_state: 'armed',
    };
  };
  window.__fireArmedControlOperation = () => {
    if (!armedControlOperation) return false;
    if (
      armedControlOperation.requireLoad
      && !window.__turnIsInFlight(armedControlOperation.since)
    ) return false;
    const operation = armedControlOperation;
    armedControlOperation = null;
    try {
      beginControlOperation(operation);
      return true;
    } catch (error) {
      window.__operationErrors.push(String(error));
      return false;
    }
  };
  const NativePeerConnection = window.RTCPeerConnection;
  const nativeSetRemoteDescription =
    NativePeerConnection.prototype.setRemoteDescription;
  const nativeCreateDataChannel =
    NativePeerConnection.prototype.createDataChannel;

  window.RTCPeerConnection = class extends NativePeerConnection {
    constructor(...args) {
      super(...args);
      this.__testPeer = ++peerSequence;
      this.__measurement = window.__activeMeasurement;
      if (
        this.__measurement
        && this.__measurement.browser_peer === undefined
      ) {
        this.__measurement.browser_peer = this.__testPeer;
      }
      window.__peers.push(this);
      this.addEventListener('iceconnectionstatechange', () => {
        if (['connected', 'completed'].includes(this.iceConnectionState)) {
          markPeer(this, 'ice_connected');
        }
      });
      // `create -> offer_post` is the client waiting for a relay candidate
      // (app.js waitForIceGathering), and when that leg blows the budget the
      // segment alone cannot say whether the wait or the work around it was
      // slow. Recording the first relay splits it. Record-only: nothing is
      // gated on these, they exist so a recurrence explains itself.
      this.addEventListener('icecandidate', (event) => {
        const candidate = event.candidate && event.candidate.candidate;
        if (candidate && candidate.includes('typ relay')) {
          markPeer(this, 'first_relay');
        }
      });
    }
  };
  NativePeerConnection.prototype.setRemoteDescription = function (...args) {
    markPeer(this, 'negotiate');
    return nativeSetRemoteDescription.apply(this, args);
  };
  NativePeerConnection.prototype.createDataChannel = function (...args) {
    const channel = nativeCreateDataChannel.apply(this, args);
    const peer = this;
    const nativeSend = channel.send.bind(channel);
    channel.send = (data) => {
      let message = null;
      try {
        message = JSON.parse(data);
        if (message?.type === 'audio_turn') {
          window.__sent.push({
            peer: peer.__testPeer,
            sequence: ++sentSequence,
            message: {
              type: message.type,
              phase: message.phase,
              seq: message.seq,
              rate: message.rate,
              turn_id: message.turn_id,
              pcm_bytes: message.phase === 'chunk' ? atob(message.pcm).length : null,
            },
          });
        }
      } catch (error) {
        window.__parseErrors.push(String(error));
      }
      const result = nativeSend(data);
      reconnectIfArmedTurnEnded(peer, message);
      return result;
    };
    channel.addEventListener('open', () => {
      markPeer(peer, 'dc_open');
      if (
        peer.__measurement?.deferListeningUntilDataChannelOpen
        && document.getElementById('status')?.dataset.state === 'listening'
      ) {
        markListening(peer);
      }
    });
    channel.addEventListener('message', (event) => {
      try {
        const message = JSON.parse(event.data);
        window.__received.push({
          peer: peer.__testPeer,
          sequence: ++messageSequence,
          message,
        });
        if (
          peer === currentPeer()
          && armedControlOperation
          && armedControlOperation.fireWhen !== 'manual'
          && window.__turnIsInFlight(armedControlOperation.since)
        ) {
          queueMicrotask(() => window.__fireArmedControlOperation());
        }
        if (message.type === 'control_ready') markPeer(peer, 'control_ready');
        if (
          message.type === 'session'
          && isMeasurementPeer(peer)
          && typeof message.session_id === 'string'
          && message.session_id.length > 0
          && peer.__measurement.session_id === undefined
        ) {
          peer.__measurement.session_id = message.session_id;
        }
      } catch (error) {
        window.__parseErrors.push(String(error));
      }
    });
    return channel;
  };

  const nativeFetch = window.fetch;
  window.fetch = function (...args) {
    const url = (args[0] && args[0].url) || args[0] || '';
    if (typeof url === 'string' && url.includes('/api/offer')) {
      const peer = currentPeer();
      if (!isMeasurementPeer(peer)) return nativeFetch.apply(this, args);
      const measurement = peer.__measurement;
      const parsedUrl = new URL(url, window.location.href);
      if (measurement.offer_url === undefined) {
        measurement.offer_url = `${parsedUrl.pathname}${parsedUrl.search}`;
      }
      mark(measurement, 'offer_post');
      return nativeFetch.apply(this, args).then((response) => {
        if (!response.ok) return response;
        mark(measurement, 'offer_answer');
        void response.clone().json().then((answer) => {
          if (
            measurement.pc_id === undefined
            && typeof answer.pc_id === 'string'
            && answer.pc_id.length > 0
          ) {
            measurement.pc_id = answer.pc_id;
          }
          if (
            measurement.offer_session_id === undefined
            && Object.hasOwn(answer, 'session_id')
          ) {
            measurement.offer_session_id = answer.session_id;
          }
          if (
            measurement.resumed === undefined
            && typeof answer.resumed === 'boolean'
          ) {
            measurement.resumed = answer.resumed;
          }
          measurement.offer_response_observed = true;
        }).catch((error) => {
          window.__parseErrors.push(`offer response: ${String(error)}`);
          measurement.offer_response_observed = true;
        });
        return response;
      });
    }
    return nativeFetch.apply(this, args);
  };

  document.addEventListener('therapy:voice-start', (event) => {
    window.__voice.push([
      'start',
      event.detail && event.detail.mode,
      performance.now(),
    ]);
  });
  document.addEventListener('therapy:voice-end', (event) => {
    window.__voice.push([
      'end',
      event.detail && event.detail.cancelled,
      performance.now(),
    ]);
  });
  document.addEventListener('pointerdown', (event) => {
    if (!(event.target instanceof Element) || !event.target.closest('#mic')) return;
    window.__pressCaptures.push({
      press: performance.now(),
      audio_captured: null,
      pcm_samples: 0,
      status_states: [document.getElementById('status')?.dataset.state ?? null],
    });
  }, true);

  const observeStatus = () => {
    const status = document.getElementById('status');
    if (!status) return;
    new MutationObserver(() => {
      const state = status.dataset.state;
      const pressed = window.__pressCaptures.at(-1);
      if (pressed && pressed.audio_captured === null) {
        pressed.status_states.push(state ?? null);
      }
      if (state === 'listening') {
        markListening(currentPeer());
      }
    }).observe(status, {
      attributes: true,
      attributeFilter: ['data-state'],
      childList: true,
      characterData: true,
      subtree: true,
    });
  };
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', observeStatus, { once: true });
  } else {
    observeStatus();
  }

  const openSessionId = () => {
    try {
      return (0, eval)(
        "typeof openSessionId === 'string' ? openSessionId : null"
      );
    } catch {
      return null;
    }
  };
  const summarize = ({ peer, sequence, message }) => ({
    peer,
    sequence,
    type: message?.type,
    phase: message?.phase,
    seq: message?.seq,
    rate: message?.rate,
    turn_id: message?.turn_id,
    pcm_bytes: message?.pcm_bytes,
    role: message?.role,
    text: message?.text,
    state: message?.state,
    status: message?.status,
    reason: message?.reason,
    session_id: message?.session_id,
    resumed: message?.resumed,
    turns: Array.isArray(message?.turns)
      ? message.turns.slice(-40).map((turn) => ({
        role: turn?.role,
        text: turn?.text,
      }))
      : null,
  });
  window.__voiceDeliverySnapshot = () => ({
    origin: window.location.origin,
    currentPeer: currentPeer()?.__testPeer ?? null,
    currentPeerState: currentPeer()?.connectionState ?? null,
    currentPeerIceState: currentPeer()?.iceConnectionState ?? null,
    currentPeerSignalingState: currentPeer()?.signalingState ?? null,
    openSessionId: openSessionId(),
    sent: window.__sent.map(summarize),
    received: window.__received.map(summarize),
    parseErrors: window.__parseErrors.slice(),
    operationErrors: window.__operationErrors.slice(),
    measurements: window.__measurements.slice(-4).map((measurement) => ({
      label: measurement.label,
      operation: measurement.operation,
      trigger_peer: measurement.trigger_peer,
      trigger_state: measurement.trigger_state,
      browser_peer: measurement.browser_peer,
      offer_url: measurement.offer_url,
      pc_id: measurement.pc_id,
      offer_session_id: measurement.offer_session_id,
      offer_response_observed: measurement.offer_response_observed,
      session_id: measurement.session_id,
      resumed: measurement.resumed,
      create: measurement.create,
      first_relay: measurement.first_relay,
      offer_post: measurement.offer_post,
      offer_answer: measurement.offer_answer,
      negotiate: measurement.negotiate,
      ice_connected: measurement.ice_connected,
      dc_open: measurement.dc_open,
      control_ready: measurement.control_ready,
      listening: measurement.listening,
    })),
    reconnect: {
      attempts: window.Reconnect?.attempts ?? null,
      recovering: window.Reconnect?.recovering ?? null,
      abandoned: window.Reconnect?.abandoned ?? null,
    },
    armedControlOperation: armedControlOperation
      ? { ...armedControlOperation }
      : null,
    status: (document.getElementById('status')?.textContent || '').trim(),
    micLoop: { ...window.__micLoop },
    pressCaptures: window.__pressCaptures.map((capture) => ({ ...capture })),
    voice: window.__voice.slice(),
  });
})();
"""


def _instrument(page: Page) -> None:
    page.add_init_script(AC12_CONTROL_MEASUREMENT_INSTRUMENT + V62_CAPTURE_PROBE)


def _open_new_conversation(page: Page, server: str) -> None:
    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_attribute(
        "data-state", "listening", timeout=CONNECT_CEILING_MS
    )
    page.wait_for_function(
        "() => window.__currentPeerHasSession()",
        timeout=CONNECT_CEILING_MS,
    )


def _prepare_new_conversation_control(
    browser: Browser,
    server: str,
) -> tuple[BrowserContext, Page]:
    """Open the shipped control on a fresh page without taking the voice peer."""
    context = browser.new_context(permissions=["microphone", "notifications"])
    page = context.new_page()
    _instrument(page)
    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    expect(page.locator("#session-new")).to_be_visible()
    peer_count: object = page.evaluate("() => window.__peers.length")
    assert peer_count == 0, (
        "the independent conversation-create control page took a voice peer "
        f"before the shipped action: peers={peer_count!r}"
    )
    return context, page


def _message_cursor(page: Page) -> int:
    value: object = page.evaluate("() => window.__messageCursor()")
    assert isinstance(value, int), (
        f"the data-channel message cursor was not an integer: {value!r}"
    )
    assert not isinstance(value, bool), (
        f"the data-channel message cursor was a boolean, not an integer: {value!r}"
    )
    return value


def _sent_cursor(page: Page) -> int:
    value: object = page.evaluate("() => window.__sentCursor()")
    assert isinstance(value, int), (
        f"the client audio-turn cursor was not an integer: {value!r}"
    )
    assert not isinstance(value, bool), (
        f"the client audio-turn cursor was a boolean: {value!r}"
    )
    return value


def _press_capture_cursor(page: Page) -> int:
    value: object = page.evaluate("() => window.__pressCaptures.length")
    assert isinstance(value, int), (
        f"the press-capture cursor was not an integer: {value!r}"
    )
    assert not isinstance(value, bool), (
        f"the press-capture cursor was a boolean: {value!r}"
    )
    return value


def _press_mic(page: Page, pointer_id: int) -> int:
    mic = page.locator("#mic")
    mic.scroll_into_view_if_needed()
    box = mic.bounding_box()
    assert box is not None, "the microphone halo was not on screen to press"
    voice_cursor_value: object = page.evaluate("() => window.__voice.length")
    assert isinstance(voice_cursor_value, int), (
        f"the voice-event cursor was not an integer: {voice_cursor_value!r}"
    )
    assert not isinstance(voice_cursor_value, bool), (
        f"the voice-event cursor was a boolean, not an integer: {voice_cursor_value!r}"
    )
    cast("_PointerDispatcher", mic).dispatch_event(
        "pointerdown",
        {
            "pointerId": pointer_id,
            "isPrimary": True,
            "button": 0,
            "buttons": 1,
            "clientX": box["x"] + box["width"] / 2,
            "clientY": box["y"] + box["height"] / 2,
        },
    )
    page.wait_for_function(
        """cursor => window.__voice
          .slice(cursor)
          .some((event) => event[0] === 'start' && event[1] === 'hold')""",
        arg=voice_cursor_value,
        timeout=5_000,
    )
    assert_v62_capture_probe_clean(page)
    return voice_cursor_value


def _release_mic(page: Page, pointer_id: int, voice_cursor: int) -> None:
    mic = page.locator("#mic")
    box = mic.bounding_box()
    assert box is not None, "the microphone halo vanished before release"
    cast("_PointerDispatcher", mic).dispatch_event(
        "pointerup",
        {
            "pointerId": pointer_id,
            "isPrimary": True,
            "button": 0,
            "buttons": 0,
            "clientX": box["x"] + box["width"] / 2,
            "clientY": box["y"] + box["height"] / 2,
        },
    )
    page.wait_for_function(
        """cursor => window.__voice
          .slice(cursor)
          .some((event) => event[0] === 'end')""",
        arg=voice_cursor,
        timeout=5_000,
    )
    assert_v62_capture_probe_clean(page)


def _cancel_mic(page: Page, pointer_id: int, voice_cursor: int) -> None:
    """Cancel a calibration hold without completing an utterance."""
    mic = page.locator("#mic")
    cast("_PointerDispatcher", mic).dispatch_event(
        "pointercancel",
        {
            "pointerId": pointer_id,
            "isPrimary": True,
            "button": 0,
            "buttons": 0,
        },
    )
    page.wait_for_function(
        """cursor => window.__voice
          .slice(cursor)
          .some((event) => event[0] === 'end' && event[1] === true)""",
        arg=voice_cursor,
        timeout=5_000,
    )
    assert_v62_capture_probe_clean(page)


def _speak_fixed_turn(page: Page, pointer_id: int) -> tuple[int, int]:
    sent_cursor = _sent_cursor(page)
    press_cursor = _press_capture_cursor(page)
    voice_cursor = _press_mic(page, pointer_id)
    # This is the duration of the human action under test, not system synchronisation.
    page.wait_for_timeout(HOLD_MS)
    _release_mic(page, pointer_id, voice_cursor)
    return sent_cursor, press_cursor


def _speak_one_aligned_turn(page: Page, pointer_id: int) -> int:
    """Capture one complete looped WAV using observed speech boundaries."""
    calibration_cursor = _press_mic(page, pointer_id + 100)
    _wait_for_delivery(
        page,
        """() => window.__micLoop.speechTransitions >= 1
          && window.__micLoop.quietTransitions >= 1
          && window.__micLoop.state === 'quiet'""",
        None,
        "the native microphone stream never reached its trailing silence",
        timeout_ms=INFERENCE_CEILING_MS,
    )
    _cancel_mic(page, pointer_id + 100, calibration_cursor)
    baseline: object = page.evaluate(
        """() => ({
          speech: window.__micLoop.speechTransitions,
          quiet: window.__micLoop.quietTransitions,
          samples: window.__micLoop.pcmSamples,
          loop: window.__fakeMicLoopSamples,
        })"""
    )
    assert isinstance(baseline, dict), (
        f"the microphone baseline was invalid: {baseline!r}"
    )
    counts = cast("dict[object, object]", baseline)
    speech = counts.get("speech")
    quiet = counts.get("quiet")
    samples = counts.get("samples")
    loop_samples = counts.get("loop")
    assert isinstance(speech, int), (
        f"the speech-transition count was invalid: {baseline!r}"
    )
    assert isinstance(quiet, int), (
        f"the quiet-transition count was invalid: {baseline!r}"
    )
    assert isinstance(samples, int), (
        f"the PCM-sample count was invalid: {baseline!r}"
    )
    assert isinstance(loop_samples, int), (
        f"the fake microphone's loop length was invalid: {baseline!r}"
    )
    assert loop_samples > 0, (
        f"the fake microphone's loop length was not positive: {baseline!r}"
    )
    message_cursor = _message_cursor(page)
    voice_cursor = _press_mic(page, pointer_id)
    # The fixture says one sentence with a ~250ms pause inside it, so a
    # speech->quiet transition is not the end of the pass — releasing on one
    # sends the first clause alone and the server rightly answers `unheard`.
    # The last two clauses are what `test_voice_real_pipeline` already waits on:
    # a silence run long enough to be the tail rather than the gap, and a whole
    # loop of PCM actually captured.
    _wait_for_delivery(
        page,
        """counts => window.__micLoop.speechTransitions > counts.speech
          && window.__micLoop.quietTransitions > counts.quiet
          && window.__micLoop.state === 'quiet'
          && window.__micLoop.quietSamples >= counts.tail
          && window.__micLoop.pcmSamples - counts.samples >= counts.loop""",
        {
            "speech": speech,
            "quiet": quiet,
            "tail": TRAILING_SILENCE_SAMPLES,
            "samples": samples,
            "loop": loop_samples,
        },
        "the looped fixture never completed a whole spoken pass while held",
        timeout_ms=INFERENCE_CEILING_MS,
    )
    _release_mic(page, pointer_id, voice_cursor)
    return message_cursor


def _assert_quiescent(page: Page) -> None:
    expect(page.locator("#status")).to_have_attribute("data-state", "listening")
    try:
        page.wait_for_function(
            "() => window.__currentPeerHasSession() "
            "&& window.__currentPeerIsQuiescent()",
            timeout=CONNECT_CEILING_MS,
        )
    except PlaywrightTimeoutError as exc:
        raise AssertionError(
            "the idle measurement did not start from a quiescent server: the current "
            "channel had not received control readiness and session state, or it had "
            "reported inference"
        ) from exc
    parse_errors: object = page.evaluate("() => window.__parseErrors.slice()")
    assert parse_errors == [], (
        f"the server sent a data-channel message the harness could not parse: {parse_errors!r}"
    )


def _run_control_operation(
    page: Page,
    condition: str,
    operation: _ControlOperation,
    message_cursor: int,
) -> None:
    page.evaluate(
        "details => window.__runControlOperation(details)",
        {
            "label": condition,
            "operation": operation,
            "since": message_cursor,
        },
    )


def _arm_control_operation(
    page: Page,
    condition: str,
    operation: _ControlOperation,
    message_cursor: int,
) -> None:
    page.evaluate(
        "details => window.__armControlOperation(details)",
        {
            "label": condition,
            "operation": operation,
            "since": message_cursor,
        },
    )


def _arm_llm_control_operation(
    page: Page,
    condition: str,
    operation: _ControlOperation,
    message_cursor: int,
) -> None:
    page.evaluate(
        "details => window.__armLLMControlOperation(details)",
        {
            "label": condition,
            "operation": operation,
            "since": message_cursor,
        },
    )


def _fire_armed_control_operation(page: Page, condition: str) -> None:
    fired: object = page.evaluate("() => window.__fireArmedControlOperation()")
    assert fired is True, (
        f"the {condition} control operation was not armed when its LLM attempt started"
    )


def _wait_for_segments(
    page: Page,
    condition: str,
    operation: _ControlOperation,
) -> _Segments:
    try:
        page.wait_for_function(
            """args => {
              if (window.__operationErrors.length) return true;
              const measurement = window.__measurements.find(
                (candidate) => candidate.label === args.condition
              );
              return measurement
                && args.marks.every((mark) => Number.isFinite(measurement[mark]))
                && Number.isInteger(measurement.browser_peer)
                && typeof measurement.pc_id === 'string'
                && measurement.pc_id.length > 0
                && typeof measurement.offer_url === 'string'
                && measurement.offer_response_observed === true
                && (
                  args.operation === 'conversation_create'
                    ? measurement.offer_session_id === null
                    : typeof measurement.session_id === 'string'
                )
                && (
                  args.operation === 'conversation_create'
                    ? typeof measurement.resumed === 'boolean'
                    : true
                );
            }""",
            arg={
                "condition": condition,
                "marks": list(_MEASURED_MARKS),
                "operation": operation,
            },
            timeout=CONNECT_CEILING_MS,
        )
    except PlaywrightTimeoutError:
        raise AssertionError(
            f"the {condition} {operation} operation did not complete: "
            f"{_delivery_snapshot(page)!r}"
        ) from None
    operation_errors: object = page.evaluate(
        "() => window.__operationErrors.slice()"
    )
    assert operation_errors == [], (
        f"the {condition} {operation} action failed in the page: {operation_errors!r}; "
        f"snapshot={_delivery_snapshot(page)!r}"
    )
    raw: object = page.evaluate(
        """condition => window.__measurements.find(
          (candidate) => candidate.label === condition
        )""",
        condition,
    )
    assert isinstance(raw, dict), (
        f"the {condition} reconnect produced no segment marks: {raw!r}"
    )
    raw_marks = cast("dict[str, object]", raw)
    measured_operation = raw_marks.get("operation")
    assert measured_operation == operation, (
        f"the {condition} measurement targeted {measured_operation!r}, not {operation!r}"
    )
    browser_peer = raw_marks.get("browser_peer")
    assert isinstance(browser_peer, int), (
        f"the {condition} measurement had no browser peer identity: {raw_marks!r}"
    )
    assert not isinstance(browser_peer, bool), (
        f"the {condition} measurement had a boolean browser identity: {raw_marks!r}"
    )
    pc_id = raw_marks.get("pc_id")
    assert isinstance(pc_id, str), (
        f"the {condition} measurement had no server peer identity: {raw_marks!r}"
    )
    assert pc_id, f"the {condition} server peer identity was empty: {raw_marks!r}"
    offer_url = raw_marks.get("offer_url")
    assert isinstance(offer_url, str), (
        f"the {condition} measurement had no offer URL: {raw_marks!r}"
    )
    assert offer_url, f"the {condition} offer URL was empty: {raw_marks!r}"
    if operation == "conversation_create":
        assert "offer_session_id" in raw_marks, (
            f"the {condition} measurement did not record the offer session identity: "
            f"{raw_marks!r}"
        )
    offer_session_id = raw_marks.get("offer_session_id")
    assert offer_session_id is None or isinstance(offer_session_id, str), (
        f"the {condition} offer session identity was invalid: {raw_marks!r}"
    )
    session_id = raw_marks.get("session_id")
    if operation == "network_flap":
        assert isinstance(session_id, str), (
            f"the {condition} measurement had no session identity: {raw_marks!r}"
        )
        assert session_id, (
            f"the {condition} session identity was empty: {raw_marks!r}"
        )
    else:
        assert offer_session_id is None, (
            f"the {condition} fresh offer reused a session identity: {raw_marks!r}"
        )
        assert session_id is None or isinstance(session_id, str), (
            f"the {condition} fresh-session identity was invalid: {raw_marks!r}"
        )
        assert session_id is None or session_id, (
            f"the {condition} fresh-session identity was empty: {raw_marks!r}"
        )
    resumed = raw_marks.get("resumed")
    assert resumed is None or isinstance(resumed, bool), (
        f"the {condition} measurement had an invalid resumed flag: {raw_marks!r}"
    )
    if operation == "conversation_create":
        assert isinstance(resumed, bool), (
            f"the {condition} measurement had no resumed flag: {raw_marks!r}"
        )
    marks: dict[str, float] = {}
    for key in _MEASURED_MARKS:
        value = raw_marks.get(key)
        assert isinstance(value, int | float), (
            f"the {condition} reconnect never observed {key!r}: {raw_marks!r}"
        )
        assert not isinstance(value, bool), (
            f"the {condition} reconnect observed a boolean for {key!r}: {raw_marks!r}"
        )
        marks[key] = float(value)
    ordered_marks = [marks[key] for key in _MEASURED_MARKS]
    assert ordered_marks == sorted(ordered_marks), (
        f"the {condition} segment marks were not monotonic: {raw_marks!r}"
    )
    # Record-only, and optional on purpose: a connection that reaches the server
    # without a relay candidate is not this test's business to fail on.
    first_relay = raw_marks.get("first_relay")
    control_ready = raw_marks.get("control_ready")
    return _Segments(
        condition=condition,
        operation=operation,
        browser_peer=browser_peer,
        pc_id=pc_id,
        offer_url=offer_url,
        offer_session_id=offer_session_id,
        session_id=session_id,
        resumed=resumed,
        create_to_first_relay_ms=(
            float(first_relay) - marks["create"]
            if isinstance(first_relay, int | float)
            and not isinstance(first_relay, bool)
            else None
        ),
        create_to_offer_post_ms=marks["offer_post"] - marks["create"],
        offer_post_to_offer_answer_ms=marks["offer_answer"] - marks["offer_post"],
        negotiate_to_ice_connected_ms=marks["ice_connected"] - marks["negotiate"],
        ice_connected_to_dc_open_ms=marks["dc_open"] - marks["ice_connected"],
        dc_open_to_listening_ms=marks["listening"] - marks["dc_open"],
        dc_open_to_control_ready_ms=(
            float(control_ready) - marks["dc_open"]
            if isinstance(control_ready, int | float)
            and not isinstance(control_ready, bool)
            else None
        ),
    )


def _completed_audio_turn_id(page: Page, sent_cursor: int) -> str:
    """Return the one real client turn completed after `sent_cursor`."""
    _wait_for_delivery(
        page,
        """cursor => window.__sent.some(
          (entry) => entry.sequence > cursor
            && entry.message.phase === 'end'
            && typeof entry.message.turn_id === 'string'
            && entry.message.turn_id.length > 0
        )""",
        sent_cursor,
        "the held utterance never completed a client audio_turn",
        timeout_ms=INFERENCE_CEILING_MS,
    )
    sent = _object_records(
        _delivery_snapshot(page).get("sent"),
        "client audio-turn records",
    )
    records = [
        record
        for record in sent
        if isinstance((sequence := record.get("sequence")), int)
        and not isinstance(sequence, bool)
        and sequence > sent_cursor
        and record.get("type") == "audio_turn"
    ]
    turn_ids = {
        value
        for record in records
        if isinstance((value := record.get("turn_id")), str) and value
    }
    assert len(turn_ids) == 1, (
        f"the held utterance did not have one exact client turn identity: {records!r}"
    )
    turn_id = next(iter(turn_ids))
    phases = [
        record.get("phase") for record in records if record.get("turn_id") == turn_id
    ]
    assert phases.count("begin") >= 1, (
        f"turn {turn_id!r} had no begin envelope: {records!r}"
    )
    assert phases.count("end") >= 1, (
        f"turn {turn_id!r} had no end envelope: {records!r}"
    )
    pcm_bytes = 0
    for record in records:
        value = record.get("pcm_bytes")
        if (
            record.get("turn_id") == turn_id
            and record.get("phase") == "chunk"
            and isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
        ):
            pcm_bytes += value
    assert pcm_bytes > 0, f"turn {turn_id!r} carried no real PCM: {records!r}"
    return turn_id


def _press_capture(page: Page, press_cursor: int) -> _PressCapture:
    """Read the first real PCM capture caused by the selected press."""
    _wait_for_delivery(
        page,
        """cursor => {
          const capture = window.__pressCaptures[cursor];
          return capture
            && Number.isFinite(capture.press)
            && Number.isFinite(capture.audio_captured)
            && Number.isInteger(capture.pcm_samples)
            && capture.pcm_samples > 0;
        }""",
        press_cursor,
        "the microphone press produced no actual PCM capture",
        timeout_ms=5_000,
    )
    raw: object = page.evaluate(
        "cursor => ({ ...window.__pressCaptures[cursor] })",
        press_cursor,
    )
    assert isinstance(raw, dict), f"the press-capture record was invalid: {raw!r}"
    capture = cast("dict[object, object]", raw)
    press = capture.get("press")
    audio_captured = capture.get("audio_captured")
    pcm_samples = capture.get("pcm_samples")
    states = capture.get("status_states")
    assert isinstance(press, int | float), (
        f"the press timestamp was invalid: {raw!r}"
    )
    assert not isinstance(press, bool), f"the press timestamp was boolean: {raw!r}"
    assert isinstance(audio_captured, int | float), (
        f"the audio-capture timestamp was invalid: {raw!r}"
    )
    assert not isinstance(audio_captured, bool), (
        f"the audio-capture timestamp was boolean: {raw!r}"
    )
    assert isinstance(pcm_samples, int), (
        f"the captured PCM count was invalid: {raw!r}"
    )
    assert not isinstance(pcm_samples, bool), (
        f"the captured PCM count was boolean: {raw!r}"
    )
    assert pcm_samples > 0, f"the microphone press captured no PCM: {raw!r}"
    assert isinstance(states, list), f"the press readiness states were invalid: {raw!r}"
    assert all(
        state is None or isinstance(state, str) for state in cast("list[object]", states)
    ), f"the press readiness states were invalid: {raw!r}"
    typed_states = cast("list[str | None]", states)
    assert typed_states, f"the microphone press recorded no readiness state: {raw!r}"
    assert typed_states[0] == "listening", (
        f"the microphone press waited for readiness instead of starting at t0: {raw!r}"
    )
    assert all(state == "listening" for state in typed_states), (
        f"the microphone entered a waiting state before actual PCM arrived: {raw!r}"
    )
    elapsed = float(audio_captured) - float(press)
    assert elapsed >= 0, f"audio was timestamped before the press: {raw!r}"
    return _PressCapture(
        press_to_audio_captured_ms=elapsed,
        pcm_samples=pcm_samples,
        status_states=tuple(typed_states),
    )


def _print_segments(
    segments: _Segments,
    *,
    server_first_send_ms: float | None,
    press: _PressCapture | None = None,
) -> None:
    relay = segments.create_to_first_relay_ms
    budgets = _IDLE_BUDGETS
    print(
        f"CONTROL_PLANE_SEGMENTS condition={segments.condition} "
        f"operation={segments.operation} pc_id={segments.pc_id} "
        f"create->first_relay="
        f"{'none' if relay is None else format(relay, '.0f') + 'ms'}(diagnostic) "
        f"create->offer_post={segments.create_to_offer_post_ms:.0f}ms"
        f"(gate={budgets.create_to_offer_post_ms:.0f}ms) "
        f"offer_post->offer_answer={segments.offer_post_to_offer_answer_ms:.0f}ms"
        f"(gate={budgets.offer_post_to_offer_answer_ms:.0f}ms) "
        f"negotiate->ice_connected={segments.negotiate_to_ice_connected_ms:.0f}ms"
        f"(gate={budgets.negotiate_to_ice_connected_ms:.0f}ms) "
        f"ice_connected->dc_open={segments.ice_connected_to_dc_open_ms:.0f}ms"
        f"(gate={budgets.ice_connected_to_dc_open_ms:.0f}ms) "
        f"dc_open->listening={segments.dc_open_to_listening_ms:.0f}ms"
        f"(gate={budgets.dc_open_to_listening_ms:.0f}ms) "
        "dc_open->control_ready="
        f"{'none' if segments.dc_open_to_control_ready_ms is None else format(segments.dc_open_to_control_ready_ms, '.0f') + 'ms'}"
        "(diagnostic) "
        "server_connected->first_send="
        f"{'none' if server_first_send_ms is None else format(server_first_send_ms, '.0f') + 'ms'}"
        f"(gate={budgets.server_connected_to_first_send_ms:.0f}ms)",
        flush=True,
    )
    if press is not None:
        print(
            "VOICE_CAPTURE_SEGMENT "
            f"press->audio_captured={press.press_to_audio_captured_ms:.0f}ms "
            "gate=HARD(no-wait-state) measurement_ceiling=5000ms(non-gate) "
            f"pcm_samples={press.pcm_samples} "
            f"status_states={json.dumps(press.status_states)}",
            flush=True,
        )


def _budget_failures(segments: _Segments, budgets: _Budgets) -> list[str]:
    failures: list[str] = []
    if segments.create_to_offer_post_ms > budgets.create_to_offer_post_ms:
        failures.append(
            f"{segments.condition} create -> offer_post took "
            f"{segments.create_to_offer_post_ms:.0f}ms, over the "
            f"{budgets.create_to_offer_post_ms:.0f}ms budget; after reconnecting, "
            "I am left waiting before the offer even leaves"
        )
    if segments.offer_post_to_offer_answer_ms > budgets.offer_post_to_offer_answer_ms:
        failures.append(
            f"{segments.condition} offer_post -> offer_answer took "
            f"{segments.offer_post_to_offer_answer_ms:.0f}ms, over the "
            f"{budgets.offer_post_to_offer_answer_ms:.0f}ms budget; the server "
            "does not answer my reconnection promptly"
        )
    if segments.negotiate_to_ice_connected_ms > budgets.negotiate_to_ice_connected_ms:
        failures.append(
            f"{segments.condition} negotiate -> ice_connected took "
            f"{segments.negotiate_to_ice_connected_ms:.0f}ms, over the "
            f"{budgets.negotiate_to_ice_connected_ms:.0f}ms budget"
        )
    if segments.ice_connected_to_dc_open_ms > budgets.ice_connected_to_dc_open_ms:
        failures.append(
            f"{segments.condition} ice_connected -> dc_open took "
            f"{segments.ice_connected_to_dc_open_ms:.0f}ms, over the "
            f"{budgets.ice_connected_to_dc_open_ms:.0f}ms budget; the peer is "
            "connected but my conversation still cannot carry messages"
        )
    if segments.dc_open_to_listening_ms > budgets.dc_open_to_listening_ms:
        failures.append(
            f"{segments.condition} dc_open -> listening took "
            f"{segments.dc_open_to_listening_ms:.0f}ms, over the "
            f"{budgets.dc_open_to_listening_ms:.0f}ms budget; the channel is open "
            "but the ring still does not tell me I can speak"
        )
    return failures


def _loaded_segment_gates(
    segments: _Segments,
    *,
    window_kind: Literal["STT", "LLM"],
    server_first_send_ms: float | None,
) -> list[_LoadedSegmentGate]:
    """Evaluate every segment, retaining passing values and missing observations."""
    budgets = _IDLE_BUDGETS
    measurements: tuple[tuple[str, float | None, float], ...] = (
        (
            "create_to_offer_post",
            segments.create_to_offer_post_ms,
            budgets.create_to_offer_post_ms,
        ),
        (
            "offer_post_to_offer_answer",
            segments.offer_post_to_offer_answer_ms,
            budgets.offer_post_to_offer_answer_ms,
        ),
        (
            "negotiate_to_ice_connected",
            segments.negotiate_to_ice_connected_ms,
            budgets.negotiate_to_ice_connected_ms,
        ),
        (
            "ice_connected_to_dc_open",
            segments.ice_connected_to_dc_open_ms,
            budgets.ice_connected_to_dc_open_ms,
        ),
        (
            "dc_open_to_listening",
            segments.dc_open_to_listening_ms,
            budgets.dc_open_to_listening_ms,
        ),
        (
            "server_connected_to_first_send",
            server_first_send_ms,
            budgets.server_connected_to_first_send_ms,
        ),
    )
    gates: list[_LoadedSegmentGate] = []
    for segment, measured_ms, gate_ms in measurements:
        failure_name = f"{window_kind}.{segment}"
        failure: str | None = None
        if measured_ms is None or not isfinite(measured_ms) or measured_ms < 0:
            measured_ms = None
            failure = f"{failure_name}: not observed; gate={gate_ms:g}ms"
        elif measured_ms > gate_ms:
            failure = (
                f"{failure_name}: measured={measured_ms!r}ms, gate={gate_ms:g}ms"
            )
        gates.append(
            {
                "failure_name": failure_name,
                "segment": segment,
                "window_kind": window_kind,
                "measured_ms": measured_ms,
                "gate_ms": gate_ms,
                "reddening_value": f">{gate_ms:g}ms or not observed",
                "failure": failure,
                "passed": failure is None,
            }
        )
    return gates


def _delivery_snapshot(page: Page) -> dict[str, object]:
    """Return bounded wire and conversation evidence for the reconnecting page."""
    value: object = page.evaluate("() => window.__voiceDeliverySnapshot()")
    assert isinstance(value, dict), (
        f"voice-delivery snapshot was not an object: {value!r}"
    )
    mapping = cast("dict[object, object]", value)
    assert all(isinstance(key, str) for key in mapping), (
        f"voice-delivery snapshot had a non-string field: {value!r}"
    )
    return cast("dict[str, object]", value)


def _object_records(value: object, label: str) -> list[dict[str, object]]:
    """Validate an external list of string-keyed records."""
    assert isinstance(value, list), f"{label} was not a list: {value!r}"
    records: list[dict[str, object]] = []
    for raw_record in cast("list[object]", value):
        assert isinstance(raw_record, dict), (
            f"{label} contained a non-object record: {raw_record!r}"
        )
        mapping = cast("dict[object, object]", raw_record)
        assert all(isinstance(key, str) for key in mapping), (
            f"{label} contained a record with a non-string field: {raw_record!r}"
        )
        records.append(cast("dict[str, object]", raw_record))
    return records


def _session_detail(page: Page, session_id: str) -> dict[str, object]:
    """Read one conversation after its accepted ACK has made persistence visible."""
    value: object = page.evaluate(
        """async (sessionId) => {
          const response = await fetch(
            `/api/sessions/${encodeURIComponent(sessionId)}`,
            { cache: 'no-store' },
          );
          return {
            ok: response.ok,
            status: response.status,
            body: await response.json(),
          };
        }""",
        session_id,
    )
    assert isinstance(value, dict), f"session response was not an object: {value!r}"
    response = cast("dict[object, object]", value)
    assert response.get("ok") is True, (
        f"session {session_id!r} returned {response.get('status')!r}: {value!r}"
    )
    body = response.get("body")
    assert isinstance(body, dict), f"session body was not an object: {body!r}"
    mapping = cast("dict[object, object]", body)
    assert all(isinstance(key, str) for key in mapping), (
        f"session body had a non-string field: {body!r}"
    )
    return cast("dict[str, object]", body)


def _every_user_turn(page: Page) -> list[dict[str, object]]:
    """Read every stored user turn in every conversation on this server.

    AC-3 binds a completed utterance to the *correct* conversation, so a second
    copy filed somewhere else is still a duplicate — and it is the copy an
    owner is least likely to find. Counting inside the conversation under test
    cannot see that one at all, so this walks the same review API the history
    browser walks, across the whole store.
    """
    value: object = page.evaluate(
        """async () => {
          const listing = await fetch('/api/sessions', { cache: 'no-store' });
          if (!listing.ok) {
            return { ok: false, where: '/api/sessions', status: listing.status };
          }
          const body = await listing.json();
          const turns = [];
          for (const session of body.sessions || []) {
            const path = `/api/sessions/${encodeURIComponent(session.id)}`;
            const response = await fetch(path, { cache: 'no-store' });
            if (!response.ok) {
              return { ok: false, where: path, status: response.status };
            }
            const detail = await response.json();
            for (const turn of detail.turns || []) {
              if (turn.role !== 'user') continue;
              turns.push({
                key: `${session.id}:${turn.id}`,
                session_id: session.id,
                client_turn_id: turn.client_turn_id ?? null,
                text: turn.text,
              });
            }
          }
          return { ok: true, turns };
        }"""
    )
    assert isinstance(value, dict), f"the store-wide read was not an object: {value!r}"
    response = cast("dict[object, object]", value)
    assert response.get("ok") is True, (
        f"reading every conversation failed at {response.get('where')!r} "
        f"with {response.get('status')!r}"
    )
    return _object_records(response.get("turns"), "store-wide user turns")


def _wait_for_delivery(
    page: Page,
    predicate: str,
    argument: object,
    failure: str,
    *,
    timeout_ms: int,
) -> None:
    """Wait for delivery evidence and attach the bounded probe on timeout."""
    try:
        page.wait_for_function(predicate, arg=argument, timeout=timeout_ms)
    except PlaywrightTimeoutError:
        raise AssertionError(f"{failure}: {_delivery_snapshot(page)!r}") from None


def _wait_for_server_event(
    cursor: ServerEventCursor,
    *,
    event_name: str,
    turn_id: str | None = None,
    pc_id: str | None = None,
    operation: str | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
) -> ServerEvent:
    """Wait for one exactly correlated structured server event."""
    expected: dict[str, object] = {"event.name": event_name}
    expected.update(
        (key, value)
        for key, value in (
            ("turn_id", turn_id),
            ("pc_id", pc_id),
            ("operation", operation),
            ("trace_id", trace_id),
            ("span_id", span_id),
        )
        if value is not None
    )
    return cursor.wait_for_fields(
        expected,
        timeout=INFERENCE_CEILING_MS / 1000,
    )


def _llm_attempt_starts(
    events: tuple[ServerEvent, ...],
    turn_id: str,
) -> list[ServerEvent]:
    """Select reply-attempt starts for one exact client turn."""
    return [
        event
        for event in events
        if event.record.get("event.name") == "llm.attempt_started"
        and event.record.get("operation") == "reply"
        and event.record.get("turn_id") == turn_id
    ]


def _llm_attempt_terminals(
    events: tuple[ServerEvent, ...],
    turn_id: str,
    trace_id: str,
    span_id: str,
) -> list[ServerEvent]:
    """Select terminals carrying one exact LLM attempt identity."""
    return [
        event
        for event in events
        if event.record.get("event.name") == "llm.attempt"
        and event.record.get("operation") == "reply"
        and event.record.get("turn_id") == turn_id
        and event.record.get("trace_id") == trace_id
        and event.record.get("span_id") == span_id
    ]


def _wait_for_exact_llm_start(
    cursor: ServerEventCursor,
    turn_id: str,
) -> tuple[ServerEvent, str, str]:
    """Return the one live reply attempt correlated to `turn_id`."""
    try:
        started = _wait_for_server_event(
            cursor,
            event_name="llm.attempt_started",
            turn_id=turn_id,
            operation="reply",
        )
    except TimeoutError as exc:
        raise AssertionError(
            f"no exact LLM attempt started for client turn {turn_id!r}"
        ) from exc
    starts = _llm_attempt_starts(cursor.snapshot(), turn_id)
    assert len(starts) == 1, (
        f"client turn {turn_id!r} had {len(starts)} LLM attempt starts, expected one"
    )
    trace_id = started.record.get("trace_id")
    span_id = started.record.get("span_id")
    assert isinstance(trace_id, str), (
        f"LLM attempt start for client turn {turn_id!r} had no trace identity: "
        f"{started.record!r}"
    )
    assert trace_id, (
        f"LLM attempt start for client turn {turn_id!r} had an empty trace identity: "
        f"{started.record!r}"
    )
    assert isinstance(span_id, str), (
        f"LLM attempt start for client turn {turn_id!r} had no span identity: "
        f"{started.record!r}"
    )
    assert span_id, (
        f"LLM attempt start for client turn {turn_id!r} had an empty span identity: "
        f"{started.record!r}"
    )
    terminals = _llm_attempt_terminals(
        cursor.snapshot(), turn_id, trace_id, span_id
    )
    assert not terminals, (
        "LLM attempt ended before the control operation fired: "
        f"turn_id={turn_id!r} trace_id={trace_id!r} span_id={span_id!r} "
        f"terminal_ordinals={[event.ordinal for event in terminals]!r}"
    )
    return started, trace_id, span_id


def _wait_for_exact_llm_terminal(
    cursor: ServerEventCursor,
    *,
    turn_id: str,
    trace_id: str,
    span_id: str,
) -> ServerEvent:
    """Wait for the terminal carrying one exact LLM attempt identity."""
    try:
        return _wait_for_server_event(
            cursor,
            event_name="llm.attempt",
            turn_id=turn_id,
            operation="reply",
            trace_id=trace_id,
            span_id=span_id,
        )
    except TimeoutError as exc:
        raise AssertionError(
            "no exact LLM attempt terminal arrived for "
            f"turn_id={turn_id!r} trace_id={trace_id!r} span_id={span_id!r}"
        ) from exc


def _llm_boundary_failures(
    events: tuple[ServerEvent, ...],
    *,
    turn_id: str,
    trace_id: str,
    span_id: str,
    started: ServerEvent,
    terminal: ServerEvent,
) -> list[str]:
    """Require one ordered start/terminal pair for the exact LLM attempt."""
    failures: list[str] = []
    starts = _llm_attempt_starts(events, turn_id)
    if len(starts) != 1:
        failures.append(
            f"client turn {turn_id!r} had {len(starts)} LLM attempt starts, expected one"
        )
    terminals = _llm_attempt_terminals(events, turn_id, trace_id, span_id)
    if len(terminals) != 1:
        failures.append(
            "exact LLM attempt had "
            f"{len(terminals)} terminals, expected one: turn_id={turn_id!r} "
            f"trace_id={trace_id!r} span_id={span_id!r}"
        )
    if terminal.ordinal <= started.ordinal:
        failures.append(
            "exact LLM attempt terminal did not follow its start: "
            f"start={started.ordinal} terminal={terminal.ordinal}"
        )
    outcome = terminal.record.get("outcome")
    if not isinstance(outcome, str) or not outcome:
        failures.append(
            f"exact LLM attempt terminal had no outcome: {terminal.record!r}"
        )
    return failures


def _control_events(
    events: tuple[ServerEvent, ...],
    pc_id: str,
) -> list[ServerEvent]:
    """Select one server peer's authoritative control-plane lifecycle."""
    return [
        event
        for event in events
        if event.record.get("event.name") == "voice.control_plane"
        and event.record.get("pc_id") == pc_id
    ]


def _first_send_duration(events: list[ServerEvent]) -> float | None:
    matches = [
        event
        for event in events
        if event.record.get("operation") == "first_data_channel_send"
    ]
    if len(matches) != 1:
        return None
    value = matches[0].record.get("duration_ms")
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not isfinite(value)
        or value < 0
    ):
        return None
    return float(value)


def _control_failures(
    events: list[ServerEvent],
    segments: _Segments,
    *,
    decode_started: ServerEvent | None = None,
    decode_ended: ServerEvent | None = None,
    llm_started: ServerEvent | None = None,
    llm_terminal: ServerEvent | None = None,
) -> list[str]:
    failures: list[str] = []
    raw_operations = [event.record.get("operation") for event in events]
    operations = [value for value in raw_operations if isinstance(value, str)]
    expected = _CONTROL_OPERATIONS[segments.operation]
    if (
        len(operations) != len(raw_operations)
        or frozenset(operations) != expected
        or len(operations) != len(expected)
    ):
        failures.append(
            f"{segments.condition} server peer {segments.pc_id!r} had control "
            f"operations {raw_operations!r}, expected each of {sorted(expected)!r} once"
        )
    for event in events:
        operation = event.record.get("operation")
        if not isinstance(operation, str) or operation not in _CONTROL_OUTCOMES:
            continue
        outcome = event.record.get("outcome")
        if outcome not in _CONTROL_OUTCOMES[operation]:
            failures.append(
                f"{segments.condition} {operation} had outcome {outcome!r}, expected "
                f"one of {sorted(_CONTROL_OUTCOMES[operation])!r}"
            )
    if _first_send_duration(events) is None:
        failures.append(
            f"{segments.condition} had no unique non-negative first-send duration"
        )
    if decode_started is not None and decode_ended is not None:
        outside = [
            event
            for event in events
            if not decode_started.ordinal < event.ordinal < decode_ended.ordinal
        ]
        if outside:
            failures.append(
                f"{segments.condition} control operations were not fully contained "
                f"inside decode ordinals ({decode_started.ordinal}, "
                f"{decode_ended.ordinal}): "
                f"{[(event.ordinal, event.record.get('operation')) for event in outside]!r}"
            )
    if llm_started is not None and llm_terminal is not None:
        outside = [
            event
            for event in events
            if not llm_started.ordinal < event.ordinal < llm_terminal.ordinal
        ]
        if outside:
            failures.append(
                f"{segments.condition} control operations were not fully contained "
                f"inside LLM attempt ordinals ({llm_started.ordinal}, "
                f"{llm_terminal.ordinal}): "
                f"{[(event.ordinal, event.record.get('operation')) for event in outside]!r}"
            )
    return failures


def _fresh_conversation_failures(segments: _Segments) -> list[str]:
    if segments.operation != "conversation_create":
        return []
    failures: list[str] = []
    offer = urlsplit(segments.offer_url)
    query = parse_qs(offer.query)
    # The page's ordering token (`client_id`, `seq`) rides on every offer.
    if (
        offer.path != "/api/offer"
        or query.get("new_session") != ["1"]
        or "session" in query
    ):
        failures.append(
            f"{segments.condition} used {segments.offer_url!r}, not the shipped "
            "fresh-conversation offer route"
        )
    if segments.resumed is not False:
        failures.append(
            f"{segments.condition} offer response resumed existing state"
        )
    if segments.offer_session_id is not None:
        failures.append(
            f"{segments.condition} fresh offer returned existing session "
            f"{segments.offer_session_id!r}"
        )
    return failures


def _resumed_conversation_failures(
    segments: _Segments,
    original_session_id: str | None,
) -> list[str]:
    if segments.operation != "network_flap":
        return []
    failures: list[str] = []
    # `resumed` means "a stored transcript to render" (false for a session with
    # no turns yet); the reconnect invariant is the session identity below.
    if segments.resumed is None:
        failures.append(
            f"{segments.condition} replacement offer did not expose resumed"
        )
    if not segments.session_id:
        failures.append(
            f"{segments.condition} replacement conversation session identity was not observed"
        )
    elif original_session_id is not None and segments.session_id != original_session_id:
        failures.append(
            f"{segments.condition} replacement conversation session identity "
            f"{segments.session_id!r} differed from the original conversation "
            f"{original_session_id!r}"
        )
    if original_session_id is None:
        failures.append(
            f"{segments.condition} original conversation session identity was not observed"
        )
    if not segments.offer_session_id:
        failures.append(
            f"{segments.condition} replacement offer session identity was not observed"
        )
    elif (
        original_session_id is not None
        and segments.offer_session_id != original_session_id
    ):
        failures.append(
            f"{segments.condition} replacement offer session identity "
            f"{segments.offer_session_id!r} differed from the original conversation "
            f"{original_session_id!r}"
        )
    return failures


def _event_summary(event: ServerEvent) -> dict[str, object]:
    """Return the bounded fields needed to audit one correlated event."""
    return {
        "ordinal": event.ordinal,
        "event": event.record.get("event.name"),
        "operation": event.record.get("operation"),
        "outcome": event.record.get("outcome"),
        "duration_ms": event.record.get("duration_ms"),
        "pc_id": event.record.get("pc_id"),
        "turn_id": event.record.get("turn_id"),
    }


@pytest.mark.parametrize(
    "operation",
    ["network_flap", "conversation_create"],
    ids=["network-flap", "conversation-create"],
)
def test_my_reconnection_stalls_while_my_message_is_being_understood(
    operation: _ControlOperation,
    speaking_page: Page,
    real_voice_server: str,
    real_voice_server_log_path: Path,
) -> None:
    """Each shipped control operation completes during a real inference turn."""
    load_page = speaking_page
    page = speaking_page
    browser = load_page.context.browser
    assert browser is not None
    idle_control_context: BrowserContext | None = None
    loaded_control_context: BrowserContext | None = None
    llm_control_context: BrowserContext | None = None
    if operation == "conversation_create":
        _instrument(load_page)
        _open_new_conversation(load_page, real_voice_server)
        _assert_quiescent(load_page)
        idle_control_context, page = _prepare_new_conversation_control(
            browser,
            real_voice_server,
        )
    else:
        _instrument(page)
        _open_new_conversation(page, real_voice_server)
        _assert_quiescent(page)
    original_session_id: str | None = None
    if operation == "network_flap":
        observed_session_id = _delivery_snapshot(page).get("openSessionId")
        if isinstance(observed_session_id, str) and observed_session_id:
            original_session_id = observed_session_id
    idle_label = f"idle-{operation}"
    loaded_label = f"loaded-{operation}"
    llm_label = f"llm-loaded-{operation}"
    with ServerEventCursor(real_voice_server_log_path) as server_events:
        idle_message_cursor = _message_cursor(page)
        _run_control_operation(
            page,
            idle_label,
            operation,
            idle_message_cursor,
        )
        idle = _wait_for_segments(page, idle_label, operation)
        _wait_for_server_event(
            server_events,
            event_name="voice.control_plane",
            pc_id=idle.pc_id,
            operation="first_data_channel_send",
        )

        if operation == "conversation_create":
            assert idle_control_context is not None
            idle_control_context.close()
            _open_new_conversation(load_page, real_voice_server)
            _assert_quiescent(load_page)
            loaded_control_context, page = _prepare_new_conversation_control(
                browser,
                real_voice_server,
            )
        else:
            _assert_quiescent(page)
        loaded_message_cursor = _message_cursor(page)
        if operation == "network_flap":
            _arm_control_operation(
                page,
                loaded_label,
                operation,
                loaded_message_cursor,
            )
        else:
            _assert_quiescent(load_page)
        sent_cursor, press_cursor = _speak_fixed_turn(load_page, pointer_id=1)
        turn_id = _completed_audio_turn_id(load_page, sent_cursor)
        press = _press_capture(load_page, press_cursor)
        decode_started = _wait_for_server_event(
            server_events,
            event_name="voice.decode_started",
            turn_id=turn_id,
            operation="recogniser",
        )
        decode_span_id = decode_started.record.get("span_id")
        assert isinstance(decode_span_id, str), (
            "the exact load decode had no attempt identity: "
            f"{decode_started.record!r}"
        )
        assert decode_span_id, (
            "the exact load decode had an empty attempt identity: "
            f"{decode_started.record!r}"
        )
        if operation == "conversation_create":
            load_snapshot = _delivery_snapshot(load_page)
            assert load_snapshot.get("currentPeerState") == "connected", (
                "the independent load peer was not connected when its exact decode "
                f"started: {load_snapshot!r}"
            )
            _run_control_operation(
                page,
                loaded_label,
                operation,
                loaded_message_cursor,
            )
        loaded = _wait_for_segments(page, loaded_label, operation)
        _wait_for_server_event(
            server_events,
            event_name="voice.control_plane",
            pc_id=loaded.pc_id,
            operation="first_data_channel_send",
        )
        decode_ended = _wait_for_server_event(
            server_events,
            event_name="voice.recording_heard_out",
            turn_id=turn_id,
            operation="recogniser",
            span_id=decode_span_id,
        )

        if loaded_control_context is not None:
            loaded_control_context.close()
            loaded_control_context = None
        _wait_for_server_event(
            server_events,
            event_name="llm.attempt",
            turn_id=turn_id,
            operation="reply",
        )
        if operation == "conversation_create":
            llm_control_context, page = _prepare_new_conversation_control(
                browser,
                real_voice_server,
            )
        else:
            page = load_page
        llm_message_cursor = _message_cursor(page)
        _arm_llm_control_operation(
            page,
            llm_label,
            operation,
            llm_message_cursor,
        )
        llm_sent_cursor, llm_press_cursor = _speak_fixed_turn(
            load_page,
            pointer_id=2,
        )
        llm_turn_id = _completed_audio_turn_id(load_page, llm_sent_cursor)
        llm_press = _press_capture(load_page, llm_press_cursor)
        llm_started, llm_trace_id, llm_span_id = _wait_for_exact_llm_start(
            server_events,
            llm_turn_id,
        )
        _fire_armed_control_operation(page, llm_label)
        llm_loaded = _wait_for_segments(page, llm_label, operation)
        _wait_for_server_event(
            server_events,
            event_name="voice.control_plane",
            pc_id=llm_loaded.pc_id,
            operation="first_data_channel_send",
        )
        llm_terminal = _wait_for_exact_llm_terminal(
            server_events,
            turn_id=llm_turn_id,
            trace_id=llm_trace_id,
            span_id=llm_span_id,
        )
        observed_events = server_events.snapshot()

    if loaded_control_context is not None:
        loaded_control_context.close()
    if llm_control_context is not None:
        llm_control_context.close()
    idle_events = _control_events(observed_events, idle.pc_id)
    loaded_events = _control_events(observed_events, loaded.pc_id)
    llm_loaded_events = _control_events(observed_events, llm_loaded.pc_id)
    idle_first_send_ms = _first_send_duration(idle_events)
    loaded_first_send_ms = _first_send_duration(loaded_events)
    llm_loaded_first_send_ms = _first_send_duration(llm_loaded_events)
    _print_segments(
        idle,
        server_first_send_ms=idle_first_send_ms,
    )
    _print_segments(
        loaded,
        server_first_send_ms=loaded_first_send_ms,
        press=press,
    )
    _print_segments(
        llm_loaded,
        server_first_send_ms=llm_loaded_first_send_ms,
        press=llm_press,
    )

    decode_starts = [
        event
        for event in observed_events
        if event.record.get("event.name") == "voice.decode_started"
        and event.record.get("turn_id") == turn_id
        and event.record.get("operation") == "recogniser"
    ]
    decode_ends = [
        event
        for event in observed_events
        if event.record.get("event.name") == "voice.recording_heard_out"
        and event.record.get("turn_id") == turn_id
        and event.record.get("operation") == "recogniser"
    ]
    loaded_segment_gates = [
        *_loaded_segment_gates(
            loaded,
            window_kind="STT",
            server_first_send_ms=loaded_first_send_ms,
        ),
        *_loaded_segment_gates(
            llm_loaded,
            window_kind="LLM",
            server_first_send_ms=llm_loaded_first_send_ms,
        ),
    ]
    failures = [
        *_budget_failures(idle, _IDLE_BUDGETS),
        *[
            failure
            for gate in loaded_segment_gates
            if (failure := gate["failure"]) is not None
        ],
        *_control_failures(idle_events, idle),
        *_control_failures(
            loaded_events,
            loaded,
            decode_started=decode_started,
            decode_ended=decode_ended,
        ),
        *_control_failures(
            llm_loaded_events,
            llm_loaded,
            llm_started=llm_started,
            llm_terminal=llm_terminal,
        ),
        *_llm_boundary_failures(
            observed_events,
            turn_id=llm_turn_id,
            trace_id=llm_trace_id,
            span_id=llm_span_id,
            started=llm_started,
            terminal=llm_terminal,
        ),
        *_fresh_conversation_failures(idle),
        *_fresh_conversation_failures(loaded),
        *_fresh_conversation_failures(llm_loaded),
        *_resumed_conversation_failures(idle, original_session_id),
        *_resumed_conversation_failures(loaded, original_session_id),
        *_resumed_conversation_failures(llm_loaded, original_session_id),
    ]
    if (
        idle_first_send_ms is not None
        and idle_first_send_ms > _IDLE_BUDGETS.server_connected_to_first_send_ms
    ):
        failures.append(
            f"{idle.condition} server connected -> first send took "
            f"{idle_first_send_ms:.0f}ms, over the "
            f"{_IDLE_BUDGETS.server_connected_to_first_send_ms:.0f}ms idle budget"
        )
    print(
        "GATE_ASSERTION "
        + json.dumps(
            {
                "ac": "AC-12",
                "evaluated": True,
                "operation": operation,
                "turn_id": turn_id,
                "observation_window": {
                    "decode_started_ordinal": decode_started.ordinal,
                    "decode_ended_ordinal": decode_ended.ordinal,
                    "span_id": decode_span_id,
                },
                "llm_observation_window": {
                    "turn_id": llm_turn_id,
                    "trace_id": llm_trace_id,
                    "span_id": llm_span_id,
                    "start_ordinal": llm_started.ordinal,
                    "terminal_ordinal": llm_terminal.ordinal,
                    "terminal_outcome": llm_terminal.record.get("outcome"),
                },
                "decode_diagnostics": {
                    "observed_prefix_start_count": len(decode_starts),
                    "observed_prefix_start_span_ids": [
                        event.record.get("span_id") for event in decode_starts
                    ],
                    "observed_prefix_completion_count": len(decode_ends),
                    "observed_prefix_completion_span_ids": [
                        event.record.get("span_id") for event in decode_ends
                    ],
                    "prefix_closed_at_selected_completion": True,
                },
                "idle_control_events": [
                    _event_summary(event) for event in idle_events
                ],
                "loaded_control_events": [
                    _event_summary(event) for event in loaded_events
                ],
                "llm_loaded_control_events": [
                    _event_summary(event) for event in llm_loaded_events
                ],
                "loaded_segment_gates": loaded_segment_gates,
                "loaded_segment_failures": [
                    gate for gate in loaded_segment_gates if not gate["passed"]
                ],
                "reddening_values": {
                    "operation": operation,
                    "idle_browser_budgets_ms": {
                        "create_to_offer_post": 1_500,
                        "offer_post_to_offer_answer": 500,
                        "negotiate_to_ice_connected": 500,
                        "ice_connected_to_dc_open": 500,
                        "dc_open_to_listening": 500,
                        "server_connected_to_first_send": 500,
                    },
                    "loaded_numeric_budgets": {
                        gate["failure_name"]: gate["reddening_value"]
                        for gate in loaded_segment_gates
                    },
                    "loaded_full_containment_required": True,
                    "llm_exact_attempt_pair_required": True,
                    "llm_attempt_requires_turn_trace_span_identity": True,
                    "llm_terminal_absent_when_control_fires": True,
                    "loaded_full_llm_containment_required": True,
                    "missing_or_ambiguous_llm_boundary_fails": True,
                    "fresh_conversation_requires_new_session_1_and_resumed_false": True,
                    "reconnect_requires_same_session_offer_and_answer": True,
                },
                "failures": failures,
                "passed": not failures,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    assert not failures, (
        f"the {operation} control operation did not satisfy AC-12:\n- "
        + "\n- ".join(failures)
    )


def test_a_completed_voice_message_survives_a_network_flap_exactly_once(
    loop_aligned_speaking_page: Page,
    real_voice_server: str,
    spoken_sentence: str,
) -> None:
    """A completed real voice turn survives peer replacement without duplication."""
    page = loop_aligned_speaking_page
    _instrument(page)
    _open_new_conversation(page, real_voice_server)

    initial = _delivery_snapshot(page)
    old_peer = initial.get("currentPeer")
    assert isinstance(old_peer, int), (
        f"the connected peer had no integer identity: {initial!r}"
    )
    assert not isinstance(old_peer, bool), (
        f"the connected peer identity was a boolean: {initial!r}"
    )
    session_id = initial.get("openSessionId")
    assert isinstance(session_id, str), (
        f"the new conversation had no identity before the flap: {initial!r}"
    )
    assert session_id, f"the new conversation identity was empty: {initial!r}"
    initial_received = _object_records(initial.get("received"), "initial wire messages")
    old_session_frames = [
        message
        for message in initial_received
        if message.get("peer") == old_peer
        and message.get("type") == "session"
        and message.get("session_id") == session_id
    ]
    assert old_session_frames, (
        "the original peer carried no session frame for the conversation under test: "
        f"{initial_received!r}"
    )
    assert old_session_frames[-1].get("resumed") is False, (
        f"the supposedly new conversation resumed existing state: {old_session_frames!r}"
    )

    # Baseline for the store-wide duplicate check. The server outlives this
    # test, so earlier conversations legitimately hold the same sentence; only
    # what this gesture adds anywhere is this test's business.
    user_turns_before = {str(turn.get("key")) for turn in _every_user_turn(page)}

    # Close as soon as the complete envelope leaves the client. Waiting for a
    # server progress state would miss cancellation at the receipt boundary.
    page.evaluate(
        "label => window.__armReconnectOnCompletedTurnEnd(label)", "network-flap"
    )
    _speak_one_aligned_turn(page, pointer_id=2)
    # Observation window: real pointer release through the complete turn leaving
    # the old channel. This is captured before the peer is deliberately closed.
    _wait_for_delivery(
        page,
        """peer => {
          const sent = window.__voiceDeliverySnapshot().sent.filter(
            (message) => message.peer === peer && message.type === 'audio_turn'
          );
          const turnIds = [...new Set(sent
            .filter((message) => message.phase === 'chunk'
              && Number.isInteger(message.pcm_bytes)
              && message.pcm_bytes > 0)
            .map((message) => message.turn_id))];
          if (turnIds.length !== 1) return false;
          const phases = sent
            .filter((message) => message.turn_id === turnIds[0])
            .map((message) => message.phase);
          return phases.includes('begin')
            && phases.includes('chunk')
            && phases.includes('end');
        }""",
        old_peer,
        "the completed turn never left the original peer",
        timeout_ms=INFERENCE_CEILING_MS,
    )
    before_flap = _delivery_snapshot(page)
    all_old_sent = [
        message
        for message in _object_records(before_flap.get("sent"), "sent audio messages")
        if message.get("peer") == old_peer and message.get("type") == "audio_turn"
    ]
    turn_ids = {
        str(message.get("turn_id"))
        for message in all_old_sent
        if message.get("phase") == "chunk"
        and isinstance(message.get("pcm_bytes"), int)
        and not isinstance(message.get("pcm_bytes"), bool)
        and cast("int", message["pcm_bytes"]) > 0
    }
    assert len(turn_ids) == 1, (
        f"one completed gesture created {len(turn_ids)} old-peer turns: {all_old_sent!r}"
    )
    turn_id = turn_ids.pop()
    old_sent = [
        message for message in all_old_sent if str(message.get("turn_id")) == turn_id
    ]
    assert turn_id, f"the completed old-peer turn had an empty id: {all_old_sent!r}"
    assert turn_id != "None", f"the completed old-peer turn had no id: {all_old_sent!r}"
    assert any(
        message.get("phase") == "chunk"
        and isinstance(message.get("pcm_bytes"), int)
        and cast("int", message["pcm_bytes"]) > 0
        for message in old_sent
    ), f"the real captured turn carried no encoded PCM: {old_sent!r}"
    flaps = [
        measurement
        for measurement in _object_records(
            before_flap.get("measurements"), "reconnect measurements"
        )
        if measurement.get("label") == "network-flap"
    ]
    assert len(flaps) == 1, (
        "the old peer was not closed exactly once as the turn's end left it: "
        f"{before_flap!r}"
    )
    assert not before_flap.get("operationErrors"), (
        f"closing the old peer at the turn's end failed: {before_flap!r}"
    )
    _wait_for_delivery(
        page,
        """args => {
          const snapshot = window.__voiceDeliverySnapshot();
          if (snapshot.currentPeer === args.oldPeer) return false;
          const newPeer = snapshot.currentPeer;
          const sameSession = snapshot.received.some(
            (message) => message.peer === newPeer
              && message.type === 'session'
              && message.session_id === args.sessionId
          );
          const replay = snapshot.sent.filter(
            (message) => message.peer === newPeer
              && message.type === 'audio_turn'
              && message.turn_id === args.turnId
          );
          const phases = replay.map((message) => message.phase);
          return sameSession
            && phases.includes('begin')
            && phases.includes('chunk')
            && phases.includes('end');
        }""",
        {"oldPeer": old_peer, "sessionId": session_id, "turnId": turn_id},
        "the replacement peer never replayed the complete turn in the same session",
        timeout_ms=CONNECT_CEILING_MS,
    )
    _wait_for_delivery(
        page,
        """args => {
          const snapshot = window.__voiceDeliverySnapshot();
          const received = snapshot.received;
          const newPeer = snapshot.currentPeer;
          return received.some(
            (message) => message.peer === newPeer
              && message.type === 'audio_turn_ack'
              && message.turn_id === args.turnId
              && message.status === 'accepted'
          ) && received.some(
            (message) => (
              message.peer === newPeer
                && message.type === 'transcript'
                && message.role === 'user'
            ) || (
              message.peer === newPeer
                && message.type === 'session'
                && Array.isArray(message.turns)
                && message.turns.some((turn) => turn.role === 'user')
            )
          );
        }""",
        {"turnId": turn_id},
        "the replayed turn never reached an accepted user transcript",
        timeout_ms=INFERENCE_CEILING_MS,
    )
    # Pinned here, not re-read at the end. The peer that answered the replay is
    # the one every wire assertion below is about, and it is not necessarily the
    # peer that is current when they run: a long reply outlives the connection
    # carrying it, and a further reconnect resuming the same session is the app
    # working, not the message being lost. Reading `currentPeer` again would
    # quietly move the assertions onto a peer that never saw this turn.
    after_ack = _delivery_snapshot(page)
    new_peer = after_ack.get("currentPeer")
    assert isinstance(new_peer, int), (
        f"the replacement peer had no integer identity: {after_ack!r}"
    )
    assert not isinstance(new_peer, bool), (
        f"the replacement peer identity was a boolean: {after_ack!r}"
    )
    assert new_peer != old_peer, (
        f"the network flap did not replace peer {old_peer}: {after_ack!r}"
    )
    # Observation window, widened past the accepted ACK on purpose. The ACK says
    # only that the *replay* was stored, and the loss this AC guards against is a
    # second row written afterwards by the superseded pipeline, whose decode of
    # the same utterance is still running when the ACK arrives — the spec's
    # "surface minutes later" case. Snapshotting at the ACK would close the
    # window before the straggler can land, so the window ends at the companion's
    # answer: producing it required the replacement pipeline to decode the same
    # audio with the same model on the same host and then run the model, while
    # the superseded decode started earlier and owes only a write.
    #
    # The answer's TEXT, not the end of speaking it. An earlier revision waited
    # for `presence: listening` to return after the reply, and that is the wrong
    # end of the turn to wait on: it adds the whole of TTS and playback to a
    # window that already covers the decode being raced, and it needs the
    # connection to survive all of it. On 2026-08-10 a reply streamed past the
    # 90s inference ceiling and its peer was replaced mid-answer, reddening this
    # test for the machine's speed rather than for a lost or duplicated message.
    _wait_for_delivery(
        page,
        """peer => window.__voiceDeliverySnapshot().received.some(
          (message) => message.peer === peer
            && message.type === 'transcript'
            && message.role === 'assistant'
            && String(message.text || '').trim() !== ''
        )""",
        new_peer,
        "the replayed turn never got an answer from the companion",
        timeout_ms=INFERENCE_CEILING_MS,
    )

    terminal = _delivery_snapshot(page)
    terminal_sent = _object_records(terminal.get("sent"), "terminal sent messages")
    terminal_received = _object_records(
        terminal.get("received"), "terminal received messages"
    )
    replay = [
        message
        for message in terminal_sent
        if message.get("peer") == new_peer
        and message.get("type") == "audio_turn"
        and message.get("turn_id") == turn_id
    ]
    assert {message.get("phase") for message in replay}.issuperset(
        {"begin", "chunk", "end"}
    ), f"the replacement peer did not replay the complete turn: {replay!r}"
    replacement_sessions = [
        message
        for message in terminal_received
        if message.get("peer") == new_peer and message.get("type") == "session"
    ]
    assert replacement_sessions, (
        f"the replacement peer carried no session witness: {terminal_received!r}"
    )
    assert replacement_sessions[-1].get("session_id") == session_id, (
        "the replay moved the message into a different conversation: "
        f"expected={session_id!r}, observed={replacement_sessions!r}"
    )
    accepted = [
        message
        for message in terminal_received
        if message.get("peer") == new_peer
        and message.get("type") == "audio_turn_ack"
        and message.get("turn_id") == turn_id
        and message.get("status") == "accepted"
    ]
    assert accepted, (
        f"the replayed completed turn never received durable acceptance: {terminal_received!r}"
    )
    wire_transcripts = [
        message
        for message in terminal_received
        if message.get("peer") == new_peer
        and message.get("type") == "transcript"
        and message.get("role") == "user"
    ]
    wire_history: list[dict[str, object]] = []
    latest_replacement_session = replacement_sessions[-1]
    if isinstance(latest_replacement_session.get("turns"), list):
        wire_history.extend(
            turn
            for turn in _object_records(
                latest_replacement_session["turns"], "session history turns"
            )
            if turn.get("role") == "user"
        )
    wire_users = wire_transcripts or wire_history
    visible_users = cast(
        "list[str]",
        page.locator(".msg.user:not([data-voice-unheard])").evaluate_all(
            "nodes => nodes.map(node => node.dataset.transcript || node.textContent || '')"
        ),
    )
    detail = _session_detail(page, session_id)
    raw_session = detail.get("session")
    assert isinstance(raw_session, dict), (
        f"the durable response had no session object: {detail!r}"
    )
    session = cast("dict[object, object]", raw_session)
    durable_turns = _object_records(detail.get("turns"), "durable turns")
    durable_users = [turn for turn in durable_turns if turn.get("role") == "user"]
    added_user_turns = [
        turn
        for turn in _every_user_turn(page)
        if str(turn.get("key")) not in user_turns_before
    ]
    # Identity, not a count: a later test's turn may land on this shared server
    # meanwhile, while a copy of this gesture still carries the id it was sent with.
    added_for_this_gesture = [
        turn for turn in added_user_turns if turn.get("client_turn_id") == turn_id
    ]
    added_elsewhere = [
        turn
        for turn in added_for_this_gesture
        if turn.get("session_id") != session_id
    ]
    added_here = [
        turn for turn in added_user_turns if turn.get("session_id") == session_id
    ]
    wire_texts = [str(message.get("text", "")).strip() for message in wire_users]
    visible_texts = [text.strip() for text in visible_users]
    durable_texts = [str(turn.get("text", "")).strip() for turn in durable_users]
    wire_passed = len(wire_texts) == 1 and is_the_utterance(
        wire_texts, [spoken_sentence], 0
    )
    visible_passed = len(visible_texts) == 1 and is_the_utterance(
        visible_texts, [spoken_sentence], 0
    )
    durable_passed = (
        terminal.get("openSessionId") == session_id
        and session.get("id") == session_id
        and len(durable_texts) == 1
        and is_the_utterance(durable_texts, [spoken_sentence], 0)
    )
    store_wide_passed = (
        len(added_for_this_gesture) == 1 and not added_elsewhere and len(added_here) == 1
    )
    print(
        "GATE_ASSERTION "
        + json.dumps(
            {
                "ac": "AC-3-network-flap",
                "evaluated": True,
                "expected_count": 1,
                "expected_text": spoken_sentence,
                "recall": {
                    "wire": identity_scores(wire_texts, [spoken_sentence]),
                    "visible": identity_scores(visible_texts, [spoken_sentence]),
                    "durable": identity_scores(durable_texts, [spoken_sentence]),
                },
                "passed": (
                    wire_passed
                    and visible_passed
                    and durable_passed
                    and store_wide_passed
                ),
                "turn_id": turn_id,
                "old_peer": old_peer,
                "replacement_peer": new_peer,
                "replayed_phases": [message.get("phase") for message in replay],
                # What the client captured, against what it replayed. A short
                # transcript has two entirely different causes and only this
                # pair separates them: equal counts mean the gesture captured a
                # short utterance and nothing was lost, while a replay shorter
                # than the capture means the flap dropped buffered audio, which
                # is partial message loss and an AC-3 defect. The mic loop's own
                # counters come along because they say whether speech was even
                # under the gesture.
                "captured": {
                    "phases": [message.get("phase") for message in old_sent],
                    "chunk_count": sum(
                        1 for message in old_sent if message.get("phase") == "chunk"
                    ),
                    "pcm_bytes": sum(
                        cast("int", message["pcm_bytes"])
                        for message in old_sent
                        if isinstance(message.get("pcm_bytes"), int)
                        and not isinstance(message.get("pcm_bytes"), bool)
                    ),
                },
                "replayed": {
                    "chunk_count": sum(
                        1 for message in replay if message.get("phase") == "chunk"
                    ),
                    "pcm_bytes": sum(
                        cast("int", message["pcm_bytes"])
                        for message in replay
                        if isinstance(message.get("pcm_bytes"), int)
                        and not isinstance(message.get("pcm_bytes"), bool)
                    ),
                },
                "mic_loop": terminal.get("micLoop"),
                "voice_events": terminal.get("voice"),
                "accepted_ack_count": len(accepted),
                "wire": {
                    "count": len(wire_texts),
                    "transcript_count": len(wire_transcripts),
                    "history_count": len(wire_history),
                    "texts": wire_texts,
                },
                "visible": {"count": len(visible_texts), "texts": visible_texts},
                "durable": {
                    "count": len(durable_texts),
                    "open_session_id": terminal.get("openSessionId"),
                    "session_id": session.get("id"),
                    "texts": durable_texts,
                },
                "store_wide": {
                    "added_count": len(added_user_turns),
                    "added_for_this_gesture_count": len(added_for_this_gesture),
                    "added_here_count": len(added_here),
                    "added_elsewhere_count": len(added_elsewhere),
                    "added": added_user_turns,
                    "baseline_count": len(user_turns_before),
                },
                "reddening_values": {
                    "replacement_peer_count": 0,
                    "accepted_ack_count": 0,
                    "user_message_count": [0, ">=2"],
                    "store_wide_added_count": [0, ">=2"],
                    "store_wide_added_elsewhere_count": ">=1",
                    "wrong_session": True,
                    "wrong_text": True,
                },
            },
            sort_keys=True,
        ),
        flush=True,
    )

    # Each exact-count absence follows a positive witness on the same surface.
    assert wire_users, (
        f"the completed utterance never became a wire user message: {terminal_received!r}"
    )
    assert len(wire_users) == 1, (
        f"the network flap emitted duplicate replacement-wire user messages: {wire_users!r}"
    )
    assert is_the_utterance(wire_texts, [spoken_sentence], 0), (
        f"the wire transcript changed the spoken words: {wire_texts!r}"
    )
    assert visible_users, (
        f"the completed utterance never rendered in the shipped UI: {visible_users!r}"
    )
    assert is_the_utterance(visible_texts, [spoken_sentence], 0), (
        f"the rendered transcript changed the spoken words: {visible_texts!r}"
    )
    assert len(visible_users) == 1, (
        f"the network flap rendered a late or duplicate user message: {visible_users!r}"
    )
    assert terminal.get("openSessionId") == session_id, (
        "the shipped UI left the conversation while the replay completed: "
        f"expected={session_id!r}, observed={terminal.get('openSessionId')!r}"
    )
    assert session.get("id") == session_id, (
        f"the server returned a different durable conversation: {session!r}"
    )
    assert durable_users, (
        f"the completed utterance never reached durable storage: {durable_turns!r}"
    )
    assert is_the_utterance(durable_texts, [spoken_sentence], 0), (
        f"the durable transcript changed the spoken words: {durable_texts!r}"
    )
    assert len(durable_users) == 1, (
        "the network flap stored a late or duplicate user message in the original "
        f"conversation: {durable_users!r}"
    )
    assert added_for_this_gesture, (
        "the completed utterance reached no conversation on this server: "
        f"baseline={len(user_turns_before)}, added={added_user_turns!r}"
    )
    assert not added_elsewhere, (
        "the network flap filed the utterance under a conversation the owner was "
        f"never in: expected={session_id!r}, observed={added_elsewhere!r}"
    )
    assert len(added_for_this_gesture) == 1, (
        f"one completed gesture stored {len(added_for_this_gesture)} user messages "
        f"across all conversations: {added_for_this_gesture!r}"
    )
    assert len(added_here) == 1, (
        f"the conversation under test gained {len(added_here)} user messages: "
        f"{added_here!r}"
    )
