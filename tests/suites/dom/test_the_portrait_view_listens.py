"""The full-screen portrait says "Just speak to talk", so opening it turns hands-free on."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.dom.ramp_microphone import (
    decode_speech_band,
    open_ramp_microphone,
    play,
    ramp_span,
    speak_in_band,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _Deliveries,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

PHONE = (390, 844)
SMALL_PHONE = (320, 568)
LARGE_PHONE = (414, 896)
SIDEWAYS = (844, 390)
LAPTOP = (1366, 633)
SPOKEN = 24_000


def _microphone(app: AppHarness, producer: str) -> _Deliveries:
    deliveries = _Deliveries(app)
    if producer == "worklet":
        simulate_default_audio_rate(app, 16_000)
    open_ramp_microphone(app, producer, in_capture_context=producer == "worklet")
    return deliveries


def _open(app: AppHarness, *, key: str | None = None) -> None:
    opener = app.page.locator("#hands-free")
    if key:
        opener.focus()
        app.page.keyboard.press(key)
    else:
        opener.click()
    expect(app.page.locator("#focus-mode")).to_be_visible()


def _close(app: AppHarness, how: str = "button") -> None:
    if how == "Escape":
        app.page.keyboard.press("Escape")
    else:
        app.page.locator("#focus-exit").click()
    expect(app.page.locator("#focus-mode")).to_be_hidden()


def _hands_free(app: AppHarness, on: bool) -> None:
    expect(app.page.locator("#hands-free")).to_have_attribute("aria-pressed", str(on).lower())


def _capture_runs(app: AppHarness, producer: str) -> None:
    app.page.wait_for_function(
        "kind => captureGraph?.kind === kind && captureSource !== null && micTrack?.enabled", arg=producer)
    app.page.wait_for_timeout(800)


def _sent(app: AppHarness, deliveries: _Deliveries) -> list[tuple[int, int, bool]]:
    turns = [*wire_turns(app).values(), *(np.frombuffer(body, dtype="<i2").tolist() for _, body in deliveries.posted)]
    return [ramp_span(decode_speech_band(turn)) for turn in turns if turn]


def _wait_until_sent(app: AppHarness, deliveries: _Deliveries, count: int) -> None:
    for _ in range(60):
        if len(_sent(app, deliveries)) >= count:
            break
        app.page.wait_for_timeout(100)
    app.page.wait_for_timeout(300)


def _connect(app: AppHarness) -> None:
    """Finish the conversation the view itself began."""
    app.page.wait_for_function("() => window.__rtc.latest() !== null")
    app.open_channel()
    app.drive("connected")


def _wait_for_speech(app: AppHarness) -> None:
    app.page.wait_for_function("() => [...nativeRows.values()].some(row => row.promoted && !row.ended)")


@pytest.mark.parametrize("size", [PHONE, LAPTOP], ids=["phone", "laptop"])
@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_what_is_said_in_the_view_is_sent_whole(app: AppHarness, producer: str, size: tuple[int, int]) -> None:
    app.page.set_viewport_size({"width": size[0], "height": size[1]})
    deliveries = _microphone(app, producer)
    speak_in_band(app)
    _open(app)
    _hands_free(app, True)
    _connect(app)
    _capture_runs(app, producer)

    play(app, SPOKEN, 0)
    _wait_until_sent(app, deliveries, 1)
    assert _sent(app, deliveries) == [(1, SPOKEN, True)]
    expect(app.page.locator("#chat .msg.user")).to_have_count(1)
    for turn in wire_turns(app):
        app.receive({"type": "audio_turn_ack", "turn_id": turn, "status": "accepted",
                     "acceptance": "durable_audio", "session_id": "test-session"})
    app.page.wait_for_timeout(500)
    play(app, 6_000, SPOKEN)
    _wait_until_sent(app, deliveries, 2)
    assert _sent(app, deliveries) == [(1, SPOKEN, True), (SPOKEN + 1, SPOKEN + 6_000, True)]

    _close(app)
    _hands_free(app, False)
    app.page.wait_for_function(
        "() => [micTrack, ...__captureLedger.clones].every(track => track?.readyState !== 'live' || !track.enabled)")


@pytest.mark.parametrize("how", ["button", "Escape"])
@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_closing_the_view_sends_already_spoken_hands_free_speech_and_clears_capture_and_cue(
    app: AppHarness, producer: str, how: str,
) -> None:
    """Closing hands-free never drops speech the user already said, and stops listening afterward."""
    deliveries = _microphone(app, producer)
    speak_in_band(app)
    _open(app)
    _connect(app)
    _capture_runs(app, producer)
    play(app, SPOKEN, 0)
    _wait_for_speech(app)
    app.page.wait_for_function(
        "() => window.Turn.state === 'capturing' && !document.getElementById('recording-cue').hidden",
        timeout=5_000,
    )
    app.page.wait_for_timeout(400)

    _close(app, how)
    _hands_free(app, False)
    after = app.page.evaluate(
        """() => ({
            hfPressed: document.getElementById('hands-free').getAttribute('aria-pressed'),
            micPressed: document.getElementById('mic').getAttribute('aria-pressed'),
            micArmed: document.getElementById('mic').classList.contains('armed'),
            micHandsFree: document.getElementById('mic').classList.contains('hands-free'),
            cueHidden: document.getElementById('recording-cue').hidden,
            turnState: window.Turn.state,
            nativeGesture,
        })"""
    )
    assert after == {
        "hfPressed": "false",
        "micPressed": "false",
        "micArmed": False,
        "micHandsFree": False,
        "cueHidden": True,
        "turnState": "sending",
        "nativeGesture": None,
    }, after
    _wait_until_sent(app, deliveries, 1)
    sent = _sent(app, deliveries)
    assert len(sent) == 1, sent
    first_sample, last_sample, contiguous = sent[0]
    assert contiguous is True, sent
    assert first_sample == 1, sent
    assert last_sample >= 4_800, sent
    app.page.wait_for_function("() => micTrack?.enabled === false")
    # Speech after closing hands-free must not open another turn.
    play(app, 8_000, SPOKEN)
    app.page.wait_for_timeout(2_500)
    assert len(_sent(app, deliveries)) == 1, "it still listened after the view was closed"


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_closing_the_view_while_idle_sends_nothing(app: AppHarness, producer: str) -> None:
    """Closing hands-free before anyone speaks exits quietly with zero phantom turns."""
    deliveries = _microphone(app, producer)
    speak_in_band(app)
    _open(app)
    _connect(app)
    _capture_runs(app, producer)

    _close(app, "button")
    _hands_free(app, False)
    app.page.wait_for_function("() => micTrack?.enabled === false")
    app.page.wait_for_timeout(500)
    assert _sent(app, deliveries) == []


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_closing_hands_free_mid_speech_then_holding_to_talk_keeps_both_messages_in_order(
    app: AppHarness, producer: str,
) -> None:
    """Reproduces production bug: speak in hands-free, close before silence endpoint, then hold-to-talk."""
    deliveries = _microphone(app, producer)
    speak_in_band(app)
    _open(app)
    _connect(app)
    _capture_runs(app, producer)

    # First message: speak in hands-free and close immediately while still active (before 1.2s endpoint).
    play(app, 12_000, 0)
    _wait_for_speech(app)
    app.page.wait_for_timeout(450)
    _close(app, "button")
    _hands_free(app, False)

    # Immediately hold-to-talk a second message right after closing hands-free.
    mic = app.page.locator("#mic")
    box = mic.bounding_box()
    assert box is not None
    app.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    app.page.mouse.down()
    try:
        expect(mic).to_have_attribute("aria-pressed", "true", timeout=5_000)
        app.page.wait_for_function(
            "() => [...nativeRows.values()].some(row => row.mode === 'hold' && row.promoted && !row.ended)",
            timeout=5_000,
        )
        play(app, 10_000, 20_000)
        app.page.wait_for_timeout(750)
    finally:
        app.page.mouse.up()

    _wait_until_sent(app, deliveries, 1)
    for turn in list(wire_turns(app)):
        app.receive({"type": "audio_turn_ack", "turn_id": turn, "status": "accepted",
                     "acceptance": "durable_audio", "session_id": "test-session"})
    _wait_until_sent(app, deliveries, 2)
    sent = _sent(app, deliveries)
    assert len(sent) == 2, f"expected both hands-free and manual hold to send, got {sent!r}"
    hf_first, hf_last, hf_ok = sent[0]
    hold_first, hold_last, hold_ok = sent[1]
    assert hf_ok is True, sent
    assert hf_first == 1, sent
    assert hf_last >= 4_800, sent
    assert hold_ok is True, sent
    assert hold_first >= 20_001, sent
    assert hold_last >= 26_000, sent
    sent_wire = app.page.evaluate(
        "() => (window.__rtc?.channel()?.sent || []).map(JSON.parse)"
    )
    speaking_ends = [
        m for m in sent_wire
        if m.get("type") == "user_speaking" and m.get("active") is False
    ]
    assert all(m.get("reason") == "endpoint" for m in speaking_ends), speaking_ends


def test_clicking_the_portrait_does_not_open_focus_or_hands_free(app: AppHarness) -> None:
    """Only #hands-free opens fullscreen portrait mode; clicking the welcome portrait does nothing."""
    portrait = app.page.locator("#avatar-frame")
    expect(portrait).to_be_visible()
    portrait.click()
    app.page.keyboard.press("Enter")
    app.page.keyboard.press(" ")
    expect(app.page.locator("#focus-mode")).to_be_hidden()
    _hands_free(app, False)


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_hands_free_button_mid_conversation_opens_view_and_returns_to_chat(
    app: AppHarness, producer: str,
) -> None:
    """Mid-conversation, tapping ∞ opens the fullscreen listening view and closing returns to chat."""
    deliveries = _microphone(app, producer)
    speak_in_band(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.receive({"type": "transcript", "role": "user", "text": "Earlier typed turn"})
    app.receive({"type": "transcript", "role": "assistant", "text": "Earlier reply"})
    expect(app.page.locator("#chat .msg")).to_have_count(2)

    _open(app)
    _hands_free(app, True)
    _capture_runs(app, producer)
    play(app, SPOKEN, 0)
    _wait_until_sent(app, deliveries, 1)
    assert _sent(app, deliveries) == [(1, SPOKEN, True)]

    _close(app)
    _hands_free(app, False)
    expect(app.page.locator("#chat .msg.user")).to_have_count(2)
    expect(app.page.locator("#chat .msg.assistant")).to_contain_text("Earlier reply")


@pytest.mark.parametrize("key", ["Enter", " "], ids=["enter", "space"])
def test_a_key_opens_the_view_and_listens(app: AppHarness, key: str) -> None:
    app.hang("/api/offer")
    _open(app, key=key)
    _hands_free(app, True)
    _close(app, "Escape")
    _hands_free(app, False)
    expect(app.page.locator("#hands-free")).to_be_focused()


def test_the_keyboard_goes_to_the_microphone_when_the_opener_is_hidden(app: AppHarness) -> None:
    _open(app, key="Enter")
    _connect(app)
    # Hide #hands-free (as in typing mode) so exit falls back cleanly to #mic.
    app.page.evaluate("() => document.getElementById('composer').classList.add('typing')")
    _close(app, "Escape")
    expect(app.page.locator("#mic")).to_be_focused()


_SHOWN = """selector => {
  const element = document.querySelector(selector), box = element.getBoundingClientRect();
  const points = [[.5, .5], [.02, .5], [.98, .5]].map(([x, y]) =>
    document.elementFromPoint(box.left + box.width * x, box.top + box.height * y));
  return box.width > 0 && box.left >= 0 && box.top >= 0 && box.right <= innerWidth
    && box.bottom <= innerHeight && points.every(hit => hit && element.contains(hit));
}"""

_OVERLAPS = """([first, second]) => {
  const a = document.querySelector(first).getBoundingClientRect();
  const b = document.querySelector(second).getBoundingClientRect();
  return a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
}"""


@pytest.mark.parametrize(
    "size",
    [SMALL_PHONE, PHONE, LARGE_PHONE, SIDEWAYS, LAPTOP],
    ids=["small-phone", "phone", "large-phone", "sideways", "laptop"],
)
@pytest.mark.parametrize(("error", "problem"), [
    ("NotAllowedError", "microphone_denied"),
    ("NotReadableError", "microphone_unavailable"),
    ("NotFoundError", "microphone_unavailable"),
])
def test_microphone_refusal_closes_focus_and_shows_notice_above_dock(
    app: AppHarness, error: str, problem: str, size: tuple[int, int],
) -> None:
    page = app.page
    page.set_viewport_size({"width": size[0], "height": size[1]})
    app.refuse_microphone(error)
    page.locator("#hands-free").click()

    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false", timeout=5_000)
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#microphone-notice")).to_have_attribute("data-cause", problem)
    expect(page.locator("#microphone-notice-text")).not_to_be_empty()
    assert page.evaluate("() => document.getElementById('controls').previousElementSibling.id") == "microphone-notice"
    assert page.evaluate(_SHOWN, "#microphone-notice"), f"#microphone-notice covered at {size}"
    assert page.evaluate(_SHOWN, "#microphone-retry"), f"#microphone-retry covered at {size}"


@pytest.mark.parametrize(
    "size",
    [SMALL_PHONE, PHONE, LARGE_PHONE, SIDEWAYS, LAPTOP],
    ids=["small-phone", "phone", "large-phone", "sideways", "laptop"],
)
def test_the_view_tells_that_the_microphone_has_no_audio(
    app: AppHarness, size: tuple[int, int],
) -> None:
    page = app.page
    page.set_viewport_size({"width": size[0], "height": size[1]})
    _open(app)
    _connect(app)
    page.wait_for_function("() => micTrack?.readyState === 'live'", timeout=8_000)
    page.evaluate(
        "() => { window.Turn.captureFailed(); window.Companion.setMicrophoneNotice('no-audio'); }"
    )

    expect(page.locator("#microphone-notice")).to_have_attribute("data-cause", "no-audio")
    expect(page.locator("#microphone-notice-text")).not_to_be_empty()
    for selector in ("#microphone-notice", "#microphone-retry", "#focus-exit", "#focus-presence"):
        assert page.evaluate(_SHOWN, selector), f"{selector} is covered or cut off"
    if size != SIDEWAYS:
        assert page.evaluate(_SHOWN, "#focus-avatar-frame"), "#focus-avatar-frame is covered or cut off"
        assert not page.evaluate(_OVERLAPS, ["#focus-exit", "#focus-avatar-frame"]), (
            "#focus-exit overlaps #focus-avatar-frame"
        )
    expect(page.locator("#focus-presence")).to_have_text(cast("str", page.evaluate("() => I18n.t('presenceMicOff')")))
    expect(page.locator("#focus-avatar-frame")).not_to_have_class("is-pulsing")
    _hands_free(app, True)

    page.keyboard.press("Tab")
    expect(page.locator("#microphone-retry")).to_be_focused()
    page.keyboard.press("Tab")
    expect(page.locator("#focus-exit")).to_be_focused()

    _close(app)
    assert page.evaluate("() => document.getElementById('controls').previousElementSibling.id") == "microphone-notice"
    assert page.evaluate(_SHOWN, "#microphone-notice")
    _hands_free(app, False)


def test_trying_again_in_the_view_listens(app: AppHarness) -> None:
    page = app.page
    _open(app)
    _connect(app)
    page.wait_for_function("() => micTrack?.readyState === 'live'", timeout=8_000)
    page.evaluate(
        "() => { window.Turn.captureFailed(); window.Companion.setMicrophoneNotice('no-audio'); }"
    )
    expect(page.locator("#microphone-retry")).to_be_visible()
    page.keyboard.press("Tab")
    page.keyboard.press("Enter")

    _hands_free(app, True)
    expect(page.locator("#microphone-retry")).to_be_hidden()
    expect(page.locator("#focus-exit")).to_be_focused()
    expect(page.locator("#focus-presence")).to_have_text(cast("str", page.evaluate("() => I18n.t('presenceListening')")))
    _close(app)
    _hands_free(app, False)


def test_the_view_does_not_say_it_listens_while_the_browser_still_asks(app: AppHarness) -> None:
    page = app.page
    page.evaluate("() => { navigator.mediaDevices.getUserMedia = () => new Promise(() => {}); }")
    _open(app)
    _connect(app)
    expect(page.locator("#presence")).to_have_attribute("data-presence", "listening")
    expect(page.locator("#focus-avatar-frame")).to_have_attribute("data-presence", "connecting")


def test_the_page_says_speaking_only_when_the_server_does(app: AppHarness) -> None:
    """The live sound element plays from the moment it is connected, silence included."""
    page = app.page
    _open(app)
    _connect(app)
    page.evaluate("() => document.getElementById('bot-audio').dispatchEvent(new Event('playing'))")
    ready = cast("str", page.evaluate("() => I18n.t('presenceListening')"))
    expect(page.locator("#focus-presence")).to_have_text(ready)
    expect(page.locator("#presence-label")).to_have_text(ready)

    app.receive({"type": "presence", "state": "speaking"})
    speaking = cast("str", page.evaluate("() => I18n.t('presenceSpeaking')"))
    expect(page.locator("#focus-presence")).to_have_text(speaking)
    expect(page.locator("#presence-label")).to_have_text(speaking)


@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize(
    "size",
    [SMALL_PHONE, PHONE, LARGE_PHONE, LAPTOP],
    ids=["small-phone", "phone", "large-phone", "laptop"],
)
def test_the_view_renders_cleanly_in_dark_and_light_themes(
    app: AppHarness, theme: str, size: tuple[int, int],
) -> None:
    page = app.page
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.evaluate("mode => { Appearance.mode = mode; }", theme)
    if theme == "light":
        expect(page.locator("html")).to_have_attribute("data-theme", "light")
    else:
        assert not page.locator("html[data-theme]").count()

    _open(app)
    _hands_free(app, True)
    _connect(app)
    for selector in ("#focus-exit", "#focus-avatar-frame", "#focus-presence"):
        assert page.evaluate(_SHOWN, selector), (theme, size, selector)
    assert not page.evaluate(_OVERLAPS, ["#focus-exit", "#focus-avatar-frame"]), (theme, size)
    assert not page.evaluate(_OVERLAPS, ["#focus-avatar-frame", "#focus-presence"]), (theme, size)
    assert page.locator("#focus-hint").count() == 0
    assert page.evaluate(
        "() => document.documentElement.scrollWidth <= window.innerWidth"
    ), (theme, size)

    _close(app)
    _hands_free(app, False)


def test_cover_closes_view_and_reopening_after_unlock_listens_again(app: AppHarness) -> None:
    _open(app)
    _hands_free(app, True)
    _connect(app)
    app.page.wait_for_function(
        "() => micTrack?.readyState === 'live' && captureSource !== null",
        timeout=8_000,
    )
    app.page.evaluate("() => document.dispatchEvent(new Event('therapy:covered'))")
    _hands_free(app, False)
    expect(app.page.locator("#focus-mode")).to_be_hidden()
    app.page.evaluate("() => document.dispatchEvent(new Event('therapy:uncovered'))")
    # Unlocking must never silently re-open a hot mic.
    _hands_free(app, False)
    expect(app.page.locator("#focus-mode")).to_be_hidden()
    # Tapping ∞ again cleanly re-enters fullscreen listening.
    _open(app)
    _hands_free(app, True)
    app.page.wait_for_function(
        "() => micTrack?.readyState === 'live' && captureSource !== null",
        timeout=8_000,
    )
    _close(app)
    _hands_free(app, False)
