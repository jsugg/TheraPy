"""A native cold hold retains speech buffered before its first PCM notification."""

from os import getenv

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_IN_THE_CAPTURE_CONTEXT,
    RAMP_MICROPHONE,
    play,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_typed_chat_without_microphone import (
    _open_chat,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

pytestmark = [
    pytest.mark.dom,
    pytest.mark.mstp,
    pytest.mark.skipif(bool(getenv("THERAPY_DOM_CAPTURE_V61")), reason="v62 native cold opening"),
]


_HOLD_FIRST_PCM = """(() => {
    let released = false;
    const pending = [];
    window.__releaseColdPcm = () => {
        released = true;
        for (const deliver of pending.splice(0)) deliver();
    };
    window.Worker = new Proxy(window.Worker, {
        construct(target, args) {
            const worker = Reflect.construct(target, args, target);
            if (!String(args[0]).includes('mic-capture-worker.js')) return worker;
            const add = worker.addEventListener.bind(worker);
            worker.addEventListener = (type, listener, options) => add(type, type === 'message'
                ? event => {
                    if (event.data?.effect?.type === 'native-first-pcm' && !released) {
                        window.__coldPcmHeld = true;
                        pending.push(() => listener.call(worker, event));
                    } else listener.call(worker, event);
                } : listener, options);
            return worker;
        },
    });
})()"""


def test_the_first_hold_keeps_speech_buffered_before_the_live_notification(app: AppHarness) -> None:
    app.page.add_init_script(_HOLD_FIRST_PCM)
    simulate_default_audio_rate(app, 16_000)
    app.reopen()
    _open_chat(app)
    page = app.page
    page.wait_for_function("() => captureGraph?.ledger?.renderNode && captureGraph.kind === 'mstp'")
    page.evaluate(RAMP_MICROPHONE)
    page.evaluate(RAMP_IN_THE_CAPTURE_CONTEXT)
    page.evaluate("""() => {
        const worker = captureGraph.worker;
        worker.addEventListener('message', event => {
            const effect = event.data?.effect;
            if (effect?.type === 'level') {
                window.__coldRampHadSignal ||= effect.level > 0;
                window.__coldRampLevel = effect.level;
            }
        });
    }""")
    page.locator("#mic").hover()
    page.mouse.down()
    try:
        page.wait_for_function("() => window.__coldPcmHeld === true")
        play(app, 3_200, 0)
        page.wait_for_function("() => window.__coldRampHadSignal && window.__coldRampLevel === 0")
        expect(page.get_by_text("Starting microphone…", exact=True)).to_be_visible()
        expect(page.locator("#recording-cue")).to_be_hidden()
        assert page.evaluate("() => nativeRows.size") == 0
        page.evaluate("() => __releaseColdPcm()")
        page.wait_for_function("() => Turn.state === Turn.STATES.CAPTURING")
        page.evaluate("() => { window.__coldRampHadSignal = false; }")
        play(app, 3_200, 3_200)
        page.wait_for_function("() => window.__coldRampHadSignal && window.__coldRampLevel === 0")
    finally:
        page.mouse.up()
    page.wait_for_function("""() => (window.__rtc.channel()?.sent || [])
        .map(message => JSON.parse(message)).some(message => message.type === 'audio_turn' && message.phase === 'end')""",
        timeout=8_000)
    turns = wire_turns(app)
    assert len(turns) == 1
    (pcm,) = turns.values()
    first = locate_with_whole_buffer_inserts(pcm, [-index for index in range(1, 3_201)])
    second = locate_with_whole_buffer_inserts(pcm, [-index for index in range(3_201, 6_401)])
    print("Buffered cold native hold", len(pcm), first, second)
    assert first["mismatch"] is None, first
    assert second["mismatch"] is None, second
    assert 0 <= first["location"] < first["location"] + 3_200 <= second["location"]
    assert all(sample == 0 for sample in pcm[first["location"] + 3_200:second["location"]])
    assert len(app.offers) == 1
