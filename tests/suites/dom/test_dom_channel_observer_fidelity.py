"""Keep the DOM channel faithful to the real observer's event contract."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Error, Page, Route

from tests.suites.e2e.test_press_at_t0_delivers_exact_audio import AC1_PROBE

pytestmark = pytest.mark.dom

_FAKE = Path(__file__).with_name("fake_webrtc.js")


def _mapping(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    mapping = cast("dict[object, object]", value)
    assert all(isinstance(key, str) for key in mapping)
    return cast("dict[str, object]", mapping)


def _fake_page(load_ui: Callable[[], Page]) -> Page:
    page = load_ui()

    def serve_document(route: Route) -> None:
        route.fulfill(
            body="<!doctype html><title>channel contract</title>",
            content_type="text/html",
        )

    page.route("http://localhost/channel-contract", serve_document)
    page.goto("http://localhost/channel-contract")
    page.add_script_tag(path=str(_FAKE))
    return page


def test_dom_channel_probe_requires_a_secure_media_origin(
    load_ui: Callable[[], Page],
) -> None:
    page = _fake_page(load_ui)
    errors: list[dict[str, object]] = []

    def capture_error(error: Error) -> None:
        errors.append(
            {"message": error.message[:512], "stack": (error.stack or "")[:4096]}
        )

    page.on("pageerror", capture_error)
    before = _mapping(
        page.evaluate(
            """() => {
              window.__setupCreateChannel = RTCPeerConnection.prototype.createDataChannel;
              return {
                href: location.href, origin: location.origin, secure: isSecureContext,
                mediaDevices: typeof navigator.mediaDevices,
                getUserMedia: typeof navigator.mediaDevices?.getUserMedia,
              };
            }"""
        )
    )
    page.add_script_tag(content=AC1_PROBE)
    after = _mapping(
        page.evaluate(
            """() => ({
              probePresent: typeof window.__ac1Probe === 'object',
              exactFunction: typeof window.__ac1ExactAudio,
              wireFunction: typeof window.__ac1WireEvidence,
              wrapperInstalled:
                RTCPeerConnection.prototype.createDataChannel !== __setupCreateChannel,
            })"""
        )
    )
    result = {"before": before, "after": after, "errors": errors}
    print(f"DOM_CHANNEL_PROBE_SETUP {json.dumps(result, sort_keys=True)}", flush=True)
    assert before["secure"] is True, result
    assert before["mediaDevices"] == "object", result
    assert before["getUserMedia"] == "function", result
    assert after["probePresent"] is True, result
    assert after["exactFunction"] == "function", result
    assert after["wireFunction"] == "function", result
    assert not errors, result
    assert after["wrapperInstalled"] is True, result


def test_dom_channel_observer_fidelity_shared_probe_observes_the_fake(
    load_ui: Callable[[], Page],
) -> None:
    page = _fake_page(load_ui)
    page.evaluate(
        """() => {
          window.__originalFakePeer = window.RTCPeerConnection;
          window.__originalFakeCreateChannel = RTCPeerConnection.prototype.createDataChannel;
        }"""
    )
    page.add_script_tag(content=AC1_PROBE)
    result = _mapping(
        page.evaluate(
            """() => {
              const before = __rtc.peers.length;
              const observedBefore = __ac1Probe.peers.length;
              const peer = new RTCPeerConnection();
              const info = {
                fakeIdentity: peer === __rtc.latest(),
                fakeInstance: peer instanceof __originalFakePeer,
                fakeDelta: __rtc.peers.length - before,
                observedDelta: __ac1Probe.peers.length - observedBefore,
                wrapperInstalled:
                  __originalFakePeer.prototype.createDataChannel !== __originalFakeCreateChannel,
                creationError: null,
                eventTarget: false,
                observedChannels: __ac1Probe.channels.length,
              };
              try {
                const channel = peer.createDataChannel('observer-contract');
                info.eventTarget = channel instanceof EventTarget;
                info.addListener = typeof channel.addEventListener;
                info.removeListener = typeof channel.removeEventListener;
                __rtc.openChannel();
                __rtc.deliver({type: 'observer-contract'});
              } catch (error) {
                info.creationError = {
                  name: error.name, message: error.message, stack: error.stack,
                };
              } finally {
                info.observedChannels = __ac1Probe.channels.length;
                info.channelOpened = __ac1Probe.channels[0]?.opened ?? false;
                info.received = __ac1Probe.received.map(message => message.type);
                peer.close();
              }
              return info;
            }"""
        )
    )
    print(f"DOM_CHANNEL_OBSERVER {json.dumps(result, sort_keys=True)}", flush=True)
    assert result["fakeIdentity"] is True, result
    assert result["fakeInstance"] is True, result
    assert result["fakeDelta"] == 1, result
    assert result["observedDelta"] == 1, result
    assert result["wrapperInstalled"] is True, result
    assert result["creationError"] is None, result
    assert result["eventTarget"] is True, result
    assert result["addListener"] == "function", result
    assert result["removeListener"] == "function", result
    assert result["observedChannels"] == 1, result
    assert result["channelOpened"] is True, result
    assert result["received"] == ["control_ready", "observer-contract"], result


def test_dom_channel_observer_fidelity_delivers_both_event_apis_once(
    load_ui: Callable[[], Page],
) -> None:
    page = _fake_page(load_ui)
    result = _mapping(
        page.evaluate(
            """() => {
              const peer = new RTCPeerConnection();
              const channel = peer.createDataChannel('event-contract');
              const events = [];
              let removed = 0;
              const info = {
                eventTarget: channel instanceof EventTarget, events, error: null,
                handlerIdentity: {},
              };
              const record = kind => function(event) {
                events.push({
                  kind, type: event.type, nativeEvent: event instanceof Event,
                  messageEvent: event instanceof MessageEvent,
                  target: event.target === channel, receiver: this === channel,
                  data: event.data ?? null, readyState: channel.readyState,
                });
              };
              try {
                for (const type of ['open', 'message', 'close']) {
                  channel.addEventListener(type, record(`listener-${type}`));
                  const handler = record(`handler-${type}`);
                  channel[`on${type}`] = handler;
                  info.handlerIdentity[type] = channel[`on${type}`] === handler;
                }
                const removable = () => { removed += 1; };
                channel.addEventListener('message', removable);
                channel.removeEventListener('message', removable);
                __rtc.openChannel();
                __rtc.openChannel();
                __rtc.deliver({type: 'event-contract'});
                channel.send('outbound-contract');
                __rtc.closeChannel();
                __rtc.closeChannel();
                info.sent = channel.sent;
                info.readyState = channel.readyState;
                try { channel.send('after-close'); }
                catch (error) { info.closedSendError = error.message; }
              } catch (error) {
                info.error = {name: error.name, message: error.message, stack: error.stack};
              } finally {
                info.removed = removed;
                peer.close();
              }
              return info;
            }"""
        )
    )
    print(f"DOM_CHANNEL_EVENTS {json.dumps(result, sort_keys=True)}", flush=True)
    assert result["error"] is None, result
    assert result["eventTarget"] is True, result
    assert result["handlerIdentity"] == {
        "open": True,
        "message": True,
        "close": True,
    }, result
    events = result["events"]
    assert isinstance(events, list), result
    records = [_mapping(item) for item in cast("list[object]", events)]
    assert [record["kind"] for record in records] == [
        "listener-open",
        "handler-open",
        "listener-message",
        "handler-message",
        "listener-message",
        "handler-message",
        "listener-close",
        "handler-close",
    ], result
    for record in records:
        assert record["nativeEvent"] is True, record
        assert record["target"] is True, record
        assert record["receiver"] is True, record
        assert record["readyState"] == (
            "closed" if record["type"] == "close" else "open"
        ), record
    messages = [record for record in records if record["type"] == "message"]
    assert len(messages) == 4, records
    assert [record["data"] for record in messages] == [
        '{"type":"control_ready"}',
        '{"type":"control_ready"}',
        '{"type":"event-contract"}',
        '{"type":"event-contract"}',
    ], messages
    assert all(record["messageEvent"] is True for record in messages), messages
    assert result["removed"] == 0, result
    assert result["sent"] == ["outbound-contract"], result
    assert result["readyState"] == "closed", result
    assert result["closedSendError"] == "channel is not open", result


def test_dom_channel_observer_fidelity_handler_order_matches_native(
    load_ui: Callable[[], Page],
) -> None:
    page = load_ui()
    page.evaluate("() => { window.__nativePeerForContract = RTCPeerConnection; }")
    page.add_script_tag(path=str(_FAKE))
    result = _mapping(
        page.evaluate(
            """() => {
              const exercise = Constructor => {
                const peer = new Constructor();
                const channel = peer.createDataChannel('handler-order-contract');
                const order = [];
                channel.addEventListener('open', () => order.push('first'));
                channel.onopen = () => order.push('old-handler');
                channel.addEventListener('open', () => order.push('last'));
                channel.onopen = () => order.push('new-handler');
                channel.dispatchEvent(new Event('open'));
                channel.onopen = null;
                channel.dispatchEvent(new Event('open'));
                peer.close();
                return order;
              };
              const native = exercise(__nativePeerForContract);
              try { return {native, fake: exercise(RTCPeerConnection), error: null}; }
              catch (error) {
                return {native, fake: null,
                  error: {name: error.name, message: error.message, stack: error.stack}};
              }
            }"""
        )
    )
    print(f"DOM_CHANNEL_HANDLER_ORDER {json.dumps(result, sort_keys=True)}", flush=True)
    assert result["native"] == ["first", "new-handler", "last", "first", "last"], result
    assert result["error"] is None, result
    assert result["fake"] == result["native"], result
