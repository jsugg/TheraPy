from pathlib import Path

import pytest
from playwright.sync_api import Page

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_mobile_settings_and_crisis import dom_browser as dom_browser

pytestmark = pytest.mark.dom


def _enable_receipts(page: Page) -> None:
    page.evaluate("""() => {
        const enabled = document.createElement('meta');
        enabled.name = 'therapy-presentation-receipts';
        document.head.append(enabled);
    }""")
    page.add_script_tag(url="/ui/presentation-receipts.js")
    page.route("**/api/presentation-receipts", lambda route: route.fulfill(status=204))
    page.evaluate("""() => {
        window.receipts = [];
        const send = window.fetch;
        window.fetch = (url, options) => {
            if (url === '/api/presentation-receipts') receipts.push(JSON.parse(options.body));
            return send(url, options);
        };
    }""")


def _connect(app: AppHarness) -> None:
    page = app.page
    page.evaluate("async () => { await startConversation(); }")
    app.open_channel()
    page.evaluate("() => __rtc.drive('connected')")


@pytest.mark.parametrize("case", [
    "clean", "muted_at_start", "muted_during", "paused_during", "barge_in", "covered",
    "hidden", "disconnected", "missing_samples", "concealed", "short", "incomplete",
    "wrong_generation", "silent_rtp", "quick_mute_for_talk",
])
def test_live_answer_receipt_requires_complete_audible_playout(app: AppHarness, case: str) -> None:
    page = app.page
    _enable_receipts(page)
    _connect(app)
    receipts = page.evaluate("""async (scenario) => {
        const answer = {type: 'answer_playout', session_id: 'test-session',
            answer_turn_id: 7, owner_generation: 'original'};
        const peer = __rtc.latest();
        let paused = false;
        Object.defineProperty(botAudio, 'paused', {get: () => paused});
        speakerOverride = true;
        applySpeaker();
        let samples = 24_000;
        let concealed = 0;
        let energy = 0.5;
        peer.getStats = async () => new Map([
            ['media', {id: 'media', type: 'inbound-rtp', kind: 'audio', codecId: 'codec',
                totalSamplesReceived: samples, concealedSamples: concealed, totalAudioEnergy: energy}],
            ['codec', {type: 'codec', clockRate: 48_000}],
        ]);
        if (scenario === 'muted_at_start') botAudio.muted = true;
        __rtc.deliver({...answer, phase: 'start'});
        await Promise.resolve();
        if (scenario === 'muted_during') {
            botAudio.muted = true;
            botAudio.dispatchEvent(new Event('volumechange'));
        }
        botAudio.muted = false;
        if (scenario === 'paused_during') {
            paused = true;
            botAudio.dispatchEvent(new Event('pause'));
            paused = false;
        }
        if (scenario === 'quick_mute_for_talk') {
            silenceRepliesForTalk('contact');
            endTalkContact('contact');
            await Promise.resolve();
            if (botAudio.muted) throw new Error('the temporary mute was not restored');
        }
        if (scenario === 'barge_in') {
            userSpeakingBegan('next');
            userSpeakingEnded('next', 'endpoint');
        }
        if (scenario === 'covered') document.dispatchEvent(new Event('therapy:covered'));
        if (scenario === 'hidden') {
            Object.defineProperty(document, 'visibilityState', {value: 'hidden', configurable: true});
            document.dispatchEvent(new Event('visibilitychange'));
            delete document.visibilityState;
        }
        if (scenario === 'disconnected') {
            __rtc.drive('disconnected');
            __rtc.drive('connected');
        }
        if (scenario !== 'short') await new Promise(resolve => setTimeout(resolve, 120));
        samples = scenario === 'missing_samples' ? undefined : 28_800;
        if (scenario === 'concealed') concealed = 4_800;
        if (scenario !== 'silent_rtp') energy += 0.25;
        __rtc.deliver({...answer, phase: 'end', completed: scenario !== 'incomplete', audio_ms: 100,
            ...(scenario === 'wrong_generation' ? {owner_generation: 'a'.repeat(32)} : {})});
        await new Promise(resolve => setTimeout(resolve, 0));
        return receipts;
    }""", case)
    # Live voice replies intentionally keep playing audibly while the tab is hidden
    # (background voice continuity), so `hidden` emits `audio_completed` as long as
    # the downlink stayed unmuted, unpaused, uncovered by an actual lock, and complete.
    if case in {"clean", "hidden"}:
        assert len(receipts) == 1
        assert receipts[0] == {
            "kind": "audio_completed", "session_id": "test-session", "answer_turn_id": 7,
            "generation": "original", "client_session_epoch_id": receipts[0]["client_session_epoch_id"],
            "event_mono_ms": receipts[0]["event_mono_ms"],
        }
        assert receipts[0]["client_session_epoch_id"]
        assert receipts[0]["event_mono_ms"] > 0
    else:
        assert receipts == []


@pytest.mark.parametrize("dom_browser", ["chromium", "webkit"], indirect=True)
@pytest.mark.parametrize("width", [320, 414, 1280])
def test_text_receipt_waits_for_the_question_inside_the_chat(app: AppHarness, width: int) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 740})
    _enable_receipts(page)
    peek = page.evaluate("""async () => {
        const update = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        document.getElementById('chat').removeAttribute('id');
        const scrollport = document.createElement('div');
        scrollport.id = 'chat';
        document.body.append(scrollport);
        scrollport.style.cssText = 'display:block; position:fixed; inset:120px 0 auto; height:240px;'
            + 'overflow:auto; overflow-anchor:none; border:0; padding:0; scroll-behavior:auto; z-index:1000';
        const top = document.createElement('div');
        const bottom = document.createElement('div');
        top.style.height = bottom.style.height = '500px';
        const message = document.createElement('div');
        message.className = 'msg assistant';
        message.style.cssText = 'display:block; margin:0; padding:0; line-height:24px';
        message.dataset.sessionId = 'test-session';
        message.dataset.turnId = '7';
        message.dataset.ownerGeneration = 'original';
        message.textContent = 'Can you answer this question?';
        scrollport.append(top, message, bottom);
        await update();
        const range = document.createRange();
        range.selectNodeContents(message);
        scrollport.scrollTop = range.getBoundingClientRect().bottom - scrollport.getBoundingClientRect().top - 1;
        window.PresentationReceipts.watch(message);
        await update();
        document.dispatchEvent(new Event('scroll'));
        await update();
        return {
            receipts: receipts.slice(),
            visibleHeight: range.getBoundingClientRect().bottom - scrollport.getBoundingClientRect().top,
        };
    }""")
    assert 0 < peek["visibleHeight"] <= 2
    assert peek["receipts"] == []

    page.evaluate("""() => {
        document.getElementById('chat').scrollTop -= 36;
        document.dispatchEvent(new Event('scroll'));
    }""")
    page.wait_for_function("() => receipts.length === 1")
    assert page.evaluate("() => receipts.map(({kind, answer_turn_id}) => [kind, answer_turn_id])") == [
        ["text_displayed", 7],
    ]


@pytest.mark.ac1_native_rtc
@pytest.mark.realtime_audio
@pytest.mark.parametrize("dom_browser", ["chromium"], indirect=True)
def test_live_answer_receipt_uses_real_received_rtp_and_audible_output(app: AppHarness) -> None:
    page = app.page
    _enable_receipts(page)
    page.add_script_tag(path=str(Path(__file__).with_name("reply_playback_fixture.js")))
    _connect(app)
    page.evaluate("async () => { await __replyProbe.ready; await __replyProbe.prepareRtp(); }")
    page.wait_for_function("() => __replyProbe.peaks[0] >= 0.015", timeout=5000)
    page.evaluate("""async () => {
        const receiver = __replyProbe.rtpPeers[1];
        __rtc.latest().getStats = receiver.getStats.bind(receiver);
        const answer = {type: 'answer_playout', session_id: 'test-session',
            answer_turn_id: 11, owner_generation: 'original'};
        __rtc.deliver({...answer, phase: 'start'});
        await new Promise(resolve => setTimeout(resolve, 420));
        __rtc.deliver({...answer, phase: 'end', completed: true, audio_ms: 320});
    }""")
    page.wait_for_function("() => receipts.some(receipt => receipt.answer_turn_id === 11)", timeout=5000)


@pytest.mark.parametrize("dom_browser", ["chromium", "webkit"], indirect=True)
def test_focus_mode_delays_text_receipt_until_the_question_is_visible(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 320, "height": 740})
    _enable_receipts(page)
    assert page.evaluate("""async () => {
        const chat = document.querySelector('#chat');
        chat.style.cssText = 'display:block; position:fixed; inset:120px 0 auto; height:240px;';
        const message = document.createElement('div');
        message.className = 'msg assistant';
        message.dataset.sessionId = 'test-session';
        message.dataset.turnId = '7';
        message.textContent = 'Can you answer this question?';
        chat.append(message);
        const focus = document.querySelector('#focus-mode');
        focus.hidden = false;
        document.documentElement.classList.add('focus-active');
        window.PresentationReceipts.watch(message);
        document.dispatchEvent(new Event('scroll'));
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        return receipts.slice();
    }""") == []
    page.evaluate("""() => {
        document.querySelector('#focus-mode').hidden = true;
        document.documentElement.classList.remove('focus-active');
    }""")
    page.wait_for_function("() => receipts.length === 1")
    assert page.evaluate("() => receipts.map(({kind, answer_turn_id}) => [kind, answer_turn_id])") == [
        ["text_displayed", 7],
    ]
