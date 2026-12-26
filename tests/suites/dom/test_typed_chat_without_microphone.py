"""Typed and voice input share one peer, with separate microphone readiness."""

from __future__ import annotations

from collections.abc import Generator
from os import getenv
from typing import Any
from unittest.mock import patch

import pytest
from playwright.sync_api import Browser, BrowserContext, expect, sync_playwright

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_IN_THE_CAPTURE_CONTEXT,
    RAMP_MICROPHONE,
    decode_speech_band,
    play,
    speak_in_band,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

pytestmark = pytest.mark.dom


@pytest.fixture(scope="module")
def dom_browser(request: pytest.FixtureRequest) -> Generator[Browser]:
    if getenv("THERAPY_TYPE_NOMIC_BROWSER") != "firefox":
        yield request.getfixturevalue("dom_browser")
        return
    with sync_playwright() as playwright:
        browser = playwright.firefox.launch(firefox_user_prefs={
            "media.navigator.streams.fake": True,
            "media.navigator.permission.disabled": True,
            "media.autoplay.default": 0,
        })
        original_new_context = browser.new_context

        def new_context(**options: Any) -> BrowserContext:
            options.pop("permissions", None)
            context = original_new_context(**options)
            # Firefox cannot load this worker's module imports on the routed DOM origin.
            context.add_init_script("""(() => {
                window.Worker = new Proxy(window.Worker, {
                    construct(target, args) {
                        if (String(args[0]).includes("/capture-v62/mic-capture-worker.js")) {
                            throw new DOMException("DOM origin does not serve worker imports", "NetworkError");
                        }
                        return Reflect.construct(target, args, target);
                    },
                });
            })()""")
            return context

        try:
            with patch.object(browser, "new_context", side_effect=new_context):
                yield browser
        finally:
            browser.close()


def _type_and_see_reply(app: AppHarness, text: str) -> None:
    app.type_message(text)
    sent = app.sent()[-1]
    assert sent["type"] == "user_text"
    assert sent["text"] == text
    assert isinstance(sent.get("client_turn_id"), str)
    assert str(sent["client_turn_id"]).startswith("webrtc-text:")
    app.receive({"type": "transcript", "role": "assistant", "text": f"Reply to {text}"})
    expect(app.page.locator("#chat .msg.assistant").last).to_contain_text(f"Reply to {text}")


def _open_chat(app: AppHarness) -> None:
    app.attempt_conversation()
    assert app.microphone_requests == 0
    app.open_channel()
    app.drive("connected")


def test_typing_and_receiving_a_reply_with_microphone_permission_denied(app: AppHarness) -> None:
    app.refuse_microphone("NotAllowedError")
    assert app.page.evaluate(
        "async () => (await navigator.permissions.query({name: 'microphone'})).state"
    ) == "denied"

    _open_chat(app)
    _type_and_see_reply(app, "I can type")
    assert app.microphone_requests == 0

    app.page.locator("#hands-free").click()
    expect(app.page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")
    assert app.microphone_requests == 1
    _type_and_see_reply(app, "I can still type")
    assert len(app.offers) == 1

    app.allow_microphone()
    app.page.evaluate("""() => {
        const getUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
        navigator.mediaDevices.getUserMedia = async (...args) => {
            const askedAt = performance.now();
            const stream = await getUserMedia(...args);
            window.__micAcquisitionMs = performance.now() - askedAt;
            return stream;
        };
    }""")
    _observe_voice_ready(app, "hands-free", "click")
    app.page.locator("#hands-free").click()
    app.page.wait_for_function(
        """() => micTrack?.readyState === 'live' && (captureGraph?.ledger
            ? captureSource?.track === micTrack && micInputPolicyReady()
              && window.__rtc.latest().getSenders()[0].track === null
            : window.__rtc.latest().getSenders()[0].track?.readyState === 'live')""",
        timeout=8_000,
    )
    assert app.microphone_requests == 2
    assert len(app.offers) == 1
    delay = app.page.evaluate("() => window.__micAcquisitionMs")
    ready = _voice_ready_ms(app)
    print(f"TYPE_NOMIC_PREGRANTED_MIC acquisition {delay:.1f} ms, press to ready {ready:.1f} ms")


def test_first_hold_waits_for_the_microphone_and_sends_the_live_audio_whole(
    app: AppHarness,
) -> None:
    simulate_default_audio_rate(app, 16_000)
    app.reopen()
    _open_chat(app)
    _type_and_see_reply(app, "First I type")
    app.page.evaluate(RAMP_MICROPHONE)
    app.page.evaluate(RAMP_IN_THE_CAPTURE_CONTEXT)
    _observe_ledger_input(app)
    app.page.evaluate("""() => {
        const getUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
        navigator.mediaDevices.getUserMedia = async (...args) => {
            window.__micAskedAt = performance.now();
            await new Promise(resolve => { window.__grantMicrophone = resolve; });
            const stream = await getUserMedia(...args);
            window.__micDeliveredAt = performance.now();
            return stream;
        };
    }""")

    _observe_voice_ready(app, "mic", "pointerdown")
    mic = app.page.locator("#mic")
    mic.hover()
    app.page.mouse.down()
    app.page.wait_for_function("() => Boolean(window.__grantMicrophone)", timeout=3_000)
    play(app, 6_400, 16_000)
    expect(app.page.get_by_text("Starting microphone…", exact=True)).to_be_visible()
    expect(app.page.locator("#recording-cue")).to_be_hidden()
    assert not any(message["type"] == "audio_turn" for message in app.sent())
    assert app.page.evaluate("() => window.Turn.state !== window.Turn.STATES.CAPTURING")
    assert app.page.evaluate("() => window.__coldLedgerInput") == []

    app.page.evaluate("() => window.__grantMicrophone()")
    expect(app.page.get_by_text("Starting microphone…", exact=True)).to_be_hidden()
    app.page.wait_for_function("() => !!captureSource", timeout=8_000)
    play(app, 8_000, 0)
    if not getenv("THERAPY_DOM_CAPTURE_V61"):
        app.page.wait_for_function("() => window.__rampEndObserved === true", timeout=8_000)
    app.page.mouse.up()
    _wait_for_audio(app)

    sent = wire_turns(app)
    assert len(sent) == 1, f"expected a complete turn: {app.sent()}"
    (samples,) = sent.values()
    if not getenv("THERAPY_DOM_CAPTURE_V61"):
        arms = [row for row in app.page.evaluate("() => window.__coldLedgerInput") if row["type"] == "arm"]
        assert len(arms) == 1
        assert arms[0]["pressMs"] >= app.page.evaluate("() => window.__micDeliveredAt")
    assert all(sample > -15_000 for sample in samples), "captured audio before the grant"
    spoken = [-index for index in range(1, 8_001)]
    assert locate_with_whole_buffer_inserts(samples, spoken)["mismatch"] is None
    assert len(app.offers) == 1
    app.page.locator("#hands-free").click()
    assert app.page.evaluate("() => window.__rampMic.requests") == 1
    delay = app.page.evaluate("() => window.__micDeliveredAt - window.__micAskedAt")
    ready = _voice_ready_ms(app)
    print(f"TYPE_NOMIC_COLD_MIC injected delay and acquisition {delay:.1f} ms, press to ready {ready:.1f} ms")


@pytest.mark.parametrize("separate_tasks", [False, True], ids=["same-task", "separate-tasks"])
def test_two_presses_share_the_pending_microphone_request(app: AppHarness, separate_tasks: bool) -> None:
    _open_chat(app)
    app.page.evaluate("""(separateTasks) => {
        const getUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
        window.__pendingMicrophoneCalls = 0;
        navigator.mediaDevices.getUserMedia = async (...args) => {
            window.__pendingMicrophoneCalls += 1;
            await new Promise(resolve => { window.__grantMicrophone = resolve; });
            return getUserMedia(...args);
        };
        const mic = document.getElementById("mic");
        const dispatch = (type, pointerId) => mic.dispatchEvent(new PointerEvent(type, {
            pointerId, isPrimary: true, button: 0, bubbles: true, cancelable: true,
        }));
        if (separateTasks) {
            window.__dispatchMicPointer = dispatch;
            return;
        }
        dispatch("pointerdown", 1);
        dispatch("pointercancel", 1);
        dispatch("pointerdown", 2);
    }""", separate_tasks)
    if separate_tasks:
        app.page.evaluate("() => window.__dispatchMicPointer('pointerdown', 1)")
        app.page.wait_for_function("() => !!window.__grantMicrophone")
        app.page.evaluate("() => window.__dispatchMicPointer('pointercancel', 1)")
        app.page.evaluate("() => window.__dispatchMicPointer('pointerdown', 2)")
    expect(app.page.get_by_text("Starting microphone…", exact=True)).to_be_visible()
    assert app.page.evaluate("() => window.__pendingMicrophoneCalls") == 1
    app.page.evaluate("() => window.__grantMicrophone()")
    expect(app.page.get_by_text("Starting microphone…", exact=True)).to_be_hidden()
    assert app.microphone_requests == 1
    assert len(app.offers) == 1



def _observe_voice_ready(app: AppHarness, control: str, event: str) -> None:
    app.page.evaluate("""([control, event]) => {
        const status = document.getElementById("turn-status");
        let pressedAt;
        let started = false;
        document.getElementById(control).addEventListener(event, () => {
            pressedAt = performance.now();
        }, {capture: true, once: true});
        const observer = new MutationObserver(() => {
            if (status.textContent === "Starting microphone…") started = true;
            else if (started) {
                window.__voiceReadyMs = performance.now() - pressedAt;
                observer.disconnect();
            }
        });
        observer.observe(status, {childList: true});
    }""", [control, event])


def _voice_ready_ms(app: AppHarness) -> float:
    return float(app.page.wait_for_function("() => window.__voiceReadyMs", timeout=8_000).json_value())


def _wait_for_audio(app: AppHarness) -> None:
    app.page.wait_for_function("""() => (window.__rtc.channel()?.sent || [])
        .map(JSON.parse).some(message => message.type === "audio_turn" && message.phase === "chunk")
        || !!document.querySelector("[data-voice-unsent]")""", timeout=8_000)
    assert app.page.locator("[data-voice-unsent]").count() == 0, app.page.evaluate(
        "() => window.__coldLedgerVerdicts"
    )
    wait_for_phase(app, "end")


def _observe_ledger_input(app: AppHarness) -> None:
    if not getenv("THERAPY_DOM_CAPTURE_V61"):
        app.page.wait_for_function("() => Boolean(captureGraph?.ledger?.renderNode)", timeout=8_000)
    app.page.evaluate("""() => {
        window.__coldLedgerInput = [];
        window.__coldLedgerVerdicts = [];
        const worker = captureGraph?.ledger && captureGraph.worker;
        if (!worker) return;
        worker.addEventListener("message", ({data}) => {
            if (data.type === "pcm" && data.pcm.includes(-8_000)) window.__rampEndObserved = true;
            const effect = data.effect;
            if (effect && ["fault", "sealed", "draft", "not-recorded", "refused"].includes(effect.type)) {
                window.__coldLedgerVerdicts.push({type: effect.type, reason: effect.reason});
            }
        });
        const post = worker.postMessage.bind(worker);
        worker.postMessage = (input, ...args) => {
            if (["arm", "cancel", "draft", "release"].includes(input.type)) {
                window.__coldLedgerInput.push({
                    type: input.type,
                    pressMs: input.pressUs / 1000 - performance.timeOrigin,
                });
            }
            return post(input, ...args);
        };
    }""")


@pytest.mark.skipif(bool(getenv("THERAPY_DOM_CAPTURE_V61")), reason="v62 capture ledger")
@pytest.mark.parametrize("end", ["release", "cancel"])
def test_a_press_ended_while_the_microphone_starts_leaves_no_turn(
    app: AppHarness, end: str,
) -> None:
    _open_chat(app)
    _observe_ledger_input(app)
    app.page.evaluate("""() => {
        const getUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
        navigator.mediaDevices.getUserMedia = async (...args) => {
            await new Promise(resolve => { window.__grantMicrophone = resolve; });
            return getUserMedia(...args);
        };
        const mic = document.getElementById("mic");
        mic.dispatchEvent(new PointerEvent("pointerdown", {
            pointerId: 1, isPrimary: true, button: 0, bubbles: true, cancelable: true,
        }));
    }""")
    if end == "release":
        expect(app.page.locator("#mic")).to_have_attribute("aria-pressed", "true", timeout=2_000)
    app.page.evaluate("""(end) => {
        const mic = document.getElementById("mic");
        mic.dispatchEvent(new PointerEvent(end === "cancel" ? "pointercancel" : "pointerup", {
            pointerId: 1, isPrimary: true, button: 0, bubbles: true, cancelable: true,
        }));
    }""", end)

    expect(app.page.get_by_text("Starting microphone…", exact=True)).to_be_hidden()
    if end == "release":
        expect(app.page.get_by_text("The microphone didn't start.", exact=False)).to_be_visible()
    app.page.evaluate("() => window.__grantMicrophone()")
    app.page.wait_for_function("() => !!captureSource", timeout=8_000)
    assert app.page.evaluate("() => window.__coldLedgerInput") == []
    assert not any(message["type"] == "audio_turn" for message in app.sent())
    expect(app.page.locator("[data-voice-unsent]")).to_have_count(0)


@pytest.mark.skipif(bool(getenv("THERAPY_DOM_CAPTURE_V61")), reason="v62 capture ledger")
def test_hands_free_owns_only_audio_delivered_after_the_microphone_starts(app: AppHarness) -> None:
    simulate_default_audio_rate(app, 16_000)
    app.reopen()
    _open_chat(app)
    app.page.evaluate(RAMP_MICROPHONE)
    app.page.evaluate(RAMP_IN_THE_CAPTURE_CONTEXT)
    speak_in_band(app)
    app.page.evaluate("""() => {
        const getUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
        navigator.mediaDevices.getUserMedia = async (...args) => {
            await new Promise(resolve => { window.__grantMicrophone = resolve; });
            return getUserMedia(...args);
        };
    }""")
    app.page.locator("#hands-free").click()
    play(app, 6_400, 16_000)
    expect(app.page.get_by_text("Starting microphone…", exact=True)).to_be_visible()
    assert app.page.evaluate("() => window.__rtc.latest().getSenders()[0].track") is None
    assert not any(message["type"] == "audio_turn" for message in app.sent())

    app.page.evaluate("() => window.__grantMicrophone()")
    expect(app.page.get_by_text("Starting microphone…", exact=True)).to_be_hidden()
    app.page.wait_for_function(
        """() => micTrack?.readyState === 'live'
            && captureSource?.track === micTrack && micInputPolicyReady()
            && window.__rtc.latest().getSenders()[0].track === null
            && performance.getEntriesByName("capture.backend").some(
                entry => entry.detail.outcome === "success")""",
        timeout=8_000,
    )
    # The detector hears the room before the first words.
    app.page.evaluate("""() => {
        window.__roomLevels = 0;
        captureGraph.worker.addEventListener("message", ({data}) => {
            if (data.type === "effect" && data.effect.type === "level") window.__roomLevels++;
        });
    }""")
    app.page.wait_for_function("() => window.__roomLevels >= 20", timeout=8_000)
    play(app, 8_000, 6_000)
    _wait_for_audio(app)
    (heard,) = wire_turns(app).values()
    samples = decode_speech_band(heard)
    assert all(sample > -15_000 for sample in samples)
    assert locate_with_whole_buffer_inserts(samples, [-n for n in range(6_001, 14_001)])["mismatch"] is None
    assert len(app.offers) == 1


@pytest.mark.parametrize("mode", ["hands-free", "hold"])
def test_voice_uses_only_the_capture_setup_it_needs(app: AppHarness, mode: str) -> None:
    _open_chat(app)
    app.page.evaluate("""() => {
        const setup = setupAudioCapture;
        const gate = new Promise(resolve => { window.__finishCaptureSetup = resolve; });
        setupAudioCapture = async (...args) => {
            window.__captureSetupEntered = true;
            await gate;
            await setup(...args);
            window.__captureSetupFinished = true;
        };
    }""")

    mic = app.page.locator("#mic")
    if mode == "hands-free":
        app.page.locator("#hands-free").click()
    else:
        mic.hover()
        app.page.mouse.down()
        expect(mic).to_have_attribute("aria-pressed", "true")
    app.page.wait_for_function("() => window.__captureSetupEntered", timeout=8_000)

    if mode == "hands-free":
        app.page.wait_for_function("() => micTrack?.readyState === 'live'", timeout=3_000)
        if app.page.evaluate("() => Boolean(captureGraph?.ledger)"):
            app.page.wait_for_timeout(300)
            assert app.page.evaluate("() => window.__rtc.latest().getSenders()[0].track") is None, (
                "hands-free put the microphone on the live sender while its capture set up"
            )
        else:
            app.page.wait_for_function(
                "() => window.__rtc.latest().getSenders()[0].track?.readyState === 'live'",
                timeout=3_000,
            )
        assert app.page.evaluate("() => !window.__captureSetupFinished")
    else:
        expect(app.page.get_by_text("Starting microphone…", exact=True)).to_be_visible()
        assert app.turn["state"] != "capturing"
        assert not any(message["type"] == "audio_turn" for message in app.sent())

    app.page.evaluate("() => window.__finishCaptureSetup()")
    app.page.wait_for_function("() => window.__captureSetupFinished", timeout=8_000)
    if mode == "hands-free" and app.page.evaluate("() => Boolean(captureGraph?.ledger)"):
        app.page.wait_for_function(
            """() => captureSource?.track === micTrack && micInputPolicyReady()
                && window.__rtc.latest().getSenders()[0].track === null""",
            timeout=3_000,
        )
    if mode == "hold":
        app.page.wait_for_function("() => window.Turn.state === 'capturing'", timeout=8_000)
        app.page.mouse.up()
    assert len(app.offers) == 1


@pytest.mark.skipif(bool(getenv("THERAPY_DOM_CAPTURE_V61")), reason="v62 capture ledger")
def test_leaving_before_a_microphone_exists_has_no_capture_interrupt(app: AppHarness) -> None:
    _open_chat(app)
    app.page.wait_for_function("() => Boolean(captureGraph?.ledger?.renderNode)", timeout=8_000)
    observed = app.page.evaluate("""async () => {
        const graph = captureGraph;
        const worker = graph.worker;
        const port = graph.ledger.renderNode.port;
        const effects = [];
        const marks = [];
        const postInput = worker.postMessage.bind(worker);
        const postToRender = port.postMessage.bind(port);
        worker.postMessage = (input, ...args) => {
            if (input.type === "interrupt") effects.push(input.type);
            return postInput(input, ...args);
        };
        port.postMessage = (message, ...args) => {
            if (message.frameMark?.sourceEpoch === null) marks.push(message.frameMark.markId);
            return postToRender(message, ...args);
        };
        await disconnectConversationForHiddenPage();
        return {effects, marks};
    }""")
    assert observed["marks"] == []
    assert observed["effects"] == []
    assert app.microphone_requests == 0
