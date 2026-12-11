"""Pin AC-12's embedded browser observer to the first operation peer."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.test_my_reconnection_stalls_while_my_message_is_being_understood import (
    AC12_CONTROL_MEASUREMENT_INSTRUMENT,
)

pytestmark = pytest.mark.dom

_HTML = """
<!doctype html>
<button id="session-new" type="button">New</button>
<div id="status" data-state="idle"></div>
"""

_BROWSER_DOUBLES = """
(() => {
  class FakeAudioWorkletNode {
    constructor() {
      this.port = new EventTarget();
      this.port.start = () => {};
    }
  }
  class FakeDataChannel extends EventTarget {
    send() {}
  }
  class FakePeerConnection extends EventTarget {
    constructor() {
      super();
      this.connectionState = 'new';
      this.iceConnectionState = 'new';
      this.signalingState = 'stable';
    }
    close() { this.connectionState = 'closed'; }
    createDataChannel() { return new FakeDataChannel(); }
    setRemoteDescription() { return Promise.resolve(); }
  }
  window.AudioWorkletNode = FakeAudioWorkletNode;
  window.RTCPeerConnection = FakePeerConnection;
})();
"""


def _instrumented_page(load_ui: Callable[..., Page]) -> Page:
    page = load_ui(html=_HTML)
    page.add_script_tag(content=_BROWSER_DOUBLES)
    page.add_script_tag(content=AC12_CONTROL_MEASUREMENT_INSTRUMENT)
    return page


def test_recovery_peer_cannot_fill_first_peer_segment_marks(
    load_ui: Callable[..., Page],
) -> None:
    page = _instrumented_page(load_ui)

    measurement: dict[str, object] = page.evaluate(
        """async () => {
          window.__runControlOperation({
            label: 'loaded',
            operation: 'conversation_create',
            since: 0,
          });
          const first = new RTCPeerConnection();
          const relay = new Event('icecandidate');
          Object.defineProperty(relay, 'candidate', {
            value: { candidate: 'candidate:1 1 tcp 1 127.0.0.1 9 typ relay' },
          });
          first.dispatchEvent(relay);
          first.iceConnectionState = 'connected';
          first.dispatchEvent(new Event('iceconnectionstatechange'));
          await first.setRemoteDescription({ type: 'answer', sdp: '' });
          const recovery = new RTCPeerConnection();
          recovery.iceConnectionState = 'connected';
          recovery.dispatchEvent(new Event('iceconnectionstatechange'));
          await recovery.setRemoteDescription({ type: 'answer', sdp: '' });
          recovery.createDataChannel('voice').dispatchEvent(new Event('open'));
          document.getElementById('status').dataset.state = 'listening';
          await Promise.resolve();
          return window.__measurements.at(-1);
        }"""
    )

    witnessed = {
        key: measurement.get(key)
        for key in ("first_relay", "ice_connected", "negotiate")
    }
    assert all(isinstance(value, int | float) for value in witnessed.values()), (
        f"the first peer did not populate its mark collection: {witnessed!r}; "
        f"measurement={measurement!r}"
    )
    contaminated = {
        key: measurement[key]
        for key in ("dc_open", "listening")
        if key in measurement
    }
    assert contaminated == {}, (
        f"the recovery peer filled first-peer marks: {contaminated!r}; "
        f"measurement={measurement!r}"
    )


def test_manual_llm_measurement_defers_listening_until_data_channel_open(
    load_ui: Callable[..., Page],
) -> None:
    page = _instrumented_page(load_ui)

    result: dict[str, dict[str, object]] = page.evaluate(
        """async () => {
          const trigger = new RTCPeerConnection();
          trigger.connectionState = 'connected';
          window.__armLLMControlOperation({
            label: 'llm-loaded-network_flap',
            operation: 'network_flap',
            since: 0,
          });
          if (!window.__fireArmedControlOperation()) {
            throw new Error('manual control operation did not fire');
          }
          const measurement = window.__measurements.at(-1);
          const replacement = new RTCPeerConnection();
          await replacement.setRemoteDescription({ type: 'answer', sdp: '' });
          document.getElementById('status').dataset.state = 'listening';
          await Promise.resolve();
          const beforeOpen = { ...measurement };
          replacement.createDataChannel('voice').dispatchEvent(new Event('open'));
          await Promise.resolve();
          return { beforeOpen, afterOpen: { ...measurement } };
        }"""
    )

    before_open = result["beforeOpen"]
    after_open = result["afterOpen"]
    assert "listening" not in before_open, (
        "the manual-fire measurement accepted a pre-open listening transition: "
        f"{before_open!r}"
    )
    dc_open = after_open.get("dc_open")
    listening = after_open.get("listening")
    assert isinstance(dc_open, int | float), after_open
    assert isinstance(listening, int | float), after_open
    assert dc_open <= listening, after_open


def test_recovery_offer_cannot_fill_missing_first_offer_metadata(
    load_ui: Callable[..., Page],
) -> None:
    page = load_ui(html=_HTML)
    page.add_script_tag(content=_BROWSER_DOUBLES)
    page.evaluate(
        """() => {
          const answers = [
            { pc_id: 'first-server-peer', session_id: null },
            { pc_id: 'recovery-server-peer', session_id: 'wrong-session', resumed: true },
          ];
          window.fetch = async () => {
            const answer = answers.shift();
            return {
              ok: true,
              clone: () => ({
                json: () => ({
                  then: (resolve) => {
                    resolve(answer);
                    return { catch: () => {} };
                  },
                }),
              }),
            };
          };
        }"""
    )
    page.add_script_tag(content=AC12_CONTROL_MEASUREMENT_INSTRUMENT)

    measurement: dict[str, object] = page.evaluate(
        """async () => {
          window.__runControlOperation({
            label: 'loaded',
            operation: 'conversation_create',
            since: 0,
          });
          new RTCPeerConnection();
          await fetch('http://test.local/api/offer?new_session=1');
          await Promise.resolve();
          await Promise.resolve();
          new RTCPeerConnection();
          await fetch('http://test.local/api/offer');
          await Promise.resolve();
          await Promise.resolve();
          return window.__measurements.at(-1);
        }"""
    )

    assert measurement.get("offer_url") == "/api/offer?new_session=1"
    assert measurement.get("pc_id") == "first-server-peer"
    assert "offer_session_id" in measurement, (
        f"the first offer's explicit null identity was not recorded: {measurement!r}"
    )
    assert measurement["offer_session_id"] is None
    assert "resumed" not in measurement, (
        f"a recovery offer filled first-offer metadata: {measurement!r}"
    )
    assert "session_id" not in measurement, (
        f"a later offer populated the data-channel session identity: {measurement!r}"
    )


def test_fresh_offer_identity_is_separate_from_first_peer_session_frame(
    load_ui: Callable[..., Page],
) -> None:
    page = load_ui(html=_HTML)
    page.add_script_tag(content=_BROWSER_DOUBLES)
    page.evaluate(
        """() => {
          window.fetch = async () => {
            const answer = {
              pc_id: 'first-server-peer',
              session_id: null,
              resumed: false,
            };
            return {
              ok: true,
              clone: () => ({
                json: () => ({
                  then: (resolve) => {
                    resolve(answer);
                    return { catch: () => {} };
                  },
                }),
              }),
            };
          };
        }"""
    )
    page.add_script_tag(content=AC12_CONTROL_MEASUREMENT_INSTRUMENT)

    measurement: dict[str, object] = page.evaluate(
        """async () => {
          window.__runControlOperation({
            label: 'loaded',
            operation: 'conversation_create',
            since: 0,
          });
          const first = new RTCPeerConnection();
          await fetch('http://test.local/api/offer?new_session=1');
          const recovery = new RTCPeerConnection();
          recovery.createDataChannel('voice').dispatchEvent(new MessageEvent('message', {
            data: JSON.stringify({ type: 'session', session_id: 'wrong-recovery' }),
          }));
          first.createDataChannel('voice').dispatchEvent(new MessageEvent('message', {
            data: JSON.stringify({ type: 'session', session_id: 'materialized-first' }),
          }));
          return window.__measurements.at(-1);
        }"""
    )

    assert measurement.get("pc_id") == "first-server-peer"
    assert measurement.get("offer_session_id") is None
    assert measurement.get("resumed") is False
    assert measurement.get("session_id") == "materialized-first"
