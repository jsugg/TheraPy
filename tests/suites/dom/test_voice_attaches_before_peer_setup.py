"""A same-task press can attach a ready device while the connection is starting."""

from os import getenv

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_typed_chat_without_microphone import (
    dom_browser as dom_browser,
)

pytestmark = [
    pytest.mark.dom,
    pytest.mark.skipif(bool(getenv("THERAPY_DOM_CAPTURE_V61")), reason="v62 AC1 timing"),
]

START = """async (device) => {
    const servers = await iceServers();
    const trail = window.peerSetupTrail = [];
    const context = new AudioContext();
    const stream = context.createMediaStreamDestination().stream;
    window.releaseDevice = null;
    navigator.mediaDevices.getUserMedia = () => {
        trail.push('mic request');
        if (device === 'prompt') {
            return new Promise(resolve => { window.releaseDevice = () => resolve(stream); });
        }
        return Promise.resolve(stream);
    };
    const attach = attachCaptureSource;
    attachCaptureSource = (...args) => {
        trail.push('mic attached');
        return attach(...args);
    };
    window.RTCPeerConnection = new Proxy(window.RTCPeerConnection, {
        construct(target, args) {
            trail.push('peer setup');
            return Reflect.construct(target, args);
        },
    });
    iceServers = () => Promise.resolve(servers);
    void startConversation().catch(observeConnectionRejection);
    if (device !== 'text') {
        document.getElementById('mic').dispatchEvent(new PointerEvent('pointerdown', {
            isPrimary: true, pointerType: 'mouse', pointerId: 1, button: 0, buttons: 1,
        }));
    }
}"""


@pytest.mark.parametrize("device", ["ready", "prompt", "text"])
def test_voice_attaches_before_peer_setup(app: AppHarness, device: str) -> None:
    page = app.page
    page.wait_for_function("() => captureGraph?.ledger && captureStandbyGraph?.ledger")
    page.evaluate(START, device)
    try:
        app.await_connection_attempt()
    finally:
        print("peer setup trace", device, page.evaluate("() => peerSetupTrail"))
    assert len(app.offers) == 1
    if device == "ready":
        assert page.evaluate("() => peerSetupTrail") == ["mic request", "mic attached", "peer setup"]
    elif device == "prompt":
        assert page.evaluate("() => peerSetupTrail") == ["mic request", "peer setup"]
        page.evaluate("() => releaseDevice()")
        page.wait_for_function("() => peerSetupTrail.at(-1) === 'mic attached'")
        assert len(app.offers) == 1
    else:
        assert page.evaluate("() => peerSetupTrail") == ["peer setup"]
