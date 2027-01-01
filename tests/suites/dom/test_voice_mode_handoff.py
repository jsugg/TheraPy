"""A quiet hands-free upload must not replace the next held recording."""

import sys
from array import array
from contextlib import suppress
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Route, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.dom.harness import (
    MSTP_WITH_WORKLET_TWIN,
    AppHarness,
    use_capture_kind,
)
from tests.suites.dom.ramp_microphone import RAMP_MICROPHONE, wait_for_phase, wire_turns
from tests.suites.dom.test_hands_free_deactivation_clears_capture_and_cue import (
    _sent_audio_turns,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_handsfree_silero_vad import (
    _PLAYER,  # pyright: ignore[reportPrivateUsage]
    _speech,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_mobile_settings_and_crisis import dom_browser as dom_browser

pytestmark = [pytest.mark.dom, pytest.mark.neural_vad, pytest.mark.realtime_audio]


@pytest.mark.parametrize(
    ("dom_browser", "producer"),
    [
        pytest.param("chromium", "mstp", marks=MSTP_WITH_WORKLET_TWIN),
        ("chromium", "worklet"),
        ("webkit", "worklet"),
    ],
    indirect=["dom_browser"],
)
@pytest.mark.parametrize("status", [202, 503], ids=["posted", "fallback"])
def test_manual_hold_keeps_its_audio_behind_pending_hands_free(
    app: AppHarness, dom_browser: object, producer: str, status: int
) -> None:
    page = app.page
    if page.evaluate("() => window.__therapyCaptureKind") != producer:
        page.wait_for_load_state("networkidle")
        use_capture_kind(app, producer)
    # Keep WebKit's MediaDevices wrapper alive with the synthetic getUserMedia installed on it.
    page.evaluate("() => { window.__testMediaDevices = navigator.mediaDevices; }")
    linux_webkit = (
        sys.platform == "linux"
        and page.context.browser is not None
        and page.context.browser.browser_type.name == "webkit"
    )
    microphone = RAMP_MICROPHONE
    if linux_webkit:
        # WPE attenuates quiet speech across a 16 kHz MediaStream feeding the device-rate worklet.
        microphone = microphone.replace("new AudioContext({ sampleRate: RATE })", "new AudioContext()", 1)
    page.evaluate(microphone)
    page.evaluate("""() => {
        addEventListener("keydown", () => {
            void __rampMic.context.resume();
            void startConversation().then(() => startVoiceInput());
        }, {once: true});
    }""")
    page.keyboard.press("Shift")
    page.wait_for_function("() => __rtc.latest() !== null && !document.getElementById('controls').hidden", timeout=10_000)
    app.open_channel()
    app.drive("connected")
    page.wait_for_function(
        "kind => captureGraph?.kind === kind && captureSource !== null && voiceCaptureWasLive",
        arg=producer,
        timeout=15_000,
    )
    assert page.evaluate("() => navigator.mediaDevices === __testMediaDevices && __rampMic.requests > 0")
    if linux_webkit:
        assert page.evaluate("() => __rampMic.context.sampleRate === captureGraph.ledger.renderContext.sampleRate")
    app.receive({
        "type": "session", "session_id": "test-session", "turns": [], "resumed": False,
        "voice_intakes": [], "capabilities": ["voice_turn_upload_v1"],
    })
    page.evaluate(_PLAYER)
    page.evaluate("""speech => {
        window.__rtc.serveAudioTurns();
        const scale = Math.max(...speech.map(Math.abs));
        window.speak = peak => {
            window.played = false;
            __playPcm(speech.map(s => Math.trunc(s * peak / scale))).then(() => { window.played = true; });
        };
        window.staged = [];
        const stage = captureRecoveryStore.stagePublication.bind(captureRecoveryStore);
        captureRecoveryStore.stagePublication = intent => {
            staged.push({id: intent.id, pcm: Array.from(intent.pcm)});
            return stage(intent);
        };
    }""", _speech()[:40_000])
    uploads: list[Route] = []

    def receive(route: Route) -> None:
        uploads.append(route)
        if len(uploads) > 1:
            route.fulfill(status=status, content_type="application/json", body="{}")

    pattern = "**/api/sessions/*/voice-turns/*"
    page.route(pattern, receive)
    page.click("#hands-free")
    page.wait_for_function(
        "() => __effects.some(e => e.name === 'capture.vad' && e.state === 'ready')", timeout=30_000,
    )
    try:
        with page.expect_request(pattern, timeout=25_000):
            page.evaluate("() => speak(1343)")
            page.wait_for_function("() => window.played", timeout=12_000)
    except PlaywrightTimeoutError as error:
        with suppress(PlaywrightError):
            state = page.evaluate("""() => ({
                played: window.played, context: __rampMic.context.state, live: voiceCaptureWasLive,
                vad: __effects.filter(e => e.name === "capture.vad").map(e => e.state),
                edges: __effects.filter(e => e.type === "detector").map(e => e.edge).slice(-12),
                staged: staged.map(({id, pcm}) => ({id, samples: pcm.length})),
                kept: __rampMic.kept.map(({id, reason, disposition, pcm}) =>
                    ({id, reason, disposition, samples: pcm.length})),
                effects: __captureLedger.workers.flatMap(w => w.effects).slice(-8),
            })""")
            error.add_note(f"First hands-free upload: {state}")
        raise
    page.click("#focus-exit")
    expect(page.locator("#focus-mode")).to_be_hidden()
    if linux_webkit:
        # Linux Playwright WPE WebKit crashes WPEWebProcess on synthetic mouse.up() after setPointerCapture().
        page.locator("#mic").focus()
        page.keyboard.down(" ")
    else:
        page.locator("#mic").hover()
        page.mouse.down()
    try:
        expect(page.locator("#mic")).to_have_attribute("aria-pressed", "true")
        page.evaluate("() => speak(16000)")
        page.wait_for_function("() => window.played", timeout=12_000)
    finally:
        if linux_webkit:
            page.keyboard.up(" ")
        else:
            page.mouse.up()
    page.wait_for_function("() => staged.length === 2", timeout=12_000)
    assert len(uploads) == 1
    uploads[0].fulfill(status=status, content_type="application/json", body="{}")
    wait_for_phase(app, "end", 2)
    frames = _sent_audio_turns(app)
    ids = [str(msg["turn_id"]) for msg in frames if msg["phase"] == "begin"]
    assert len(set(ids)) == len(ids) == len(uploads) == 2
    ends = [msg for msg in frames if msg["phase"] == "end"]
    assert [msg["turn_id"] for msg in ends] == ids
    assert [msg.get("posted", False) for msg in ends] == [status == 202] * 2
    chunks = wire_turns(app)
    assert list(chunks) == ([] if status == 202 else ids)
    captured = page.evaluate("() => staged")
    for turn, upload, clip, mode in zip(ids, uploads, captured, ("hands_free", "manual"), strict=True):
        url = urlsplit(upload.request.url)
        assert url.path == f"/api/sessions/test-session/voice-turns/{turn}"
        query = parse_qs(url.query)
        assert query["existing"] == ["1"]
        assert query["capture_mode"] == [mode]
        assert clip["id"] == turn
        samples: list[int] = clip["pcm"]
        assert upload.request.post_data_buffer == array("h", samples).tobytes()
        if status == 503:
            assert chunks[turn] == samples
        peak = max(map(abs, samples))
        if mode == "hands_free":
            assert 1_000 < peak < 1_650
        else:
            assert 12_500 < peak < 20_000
