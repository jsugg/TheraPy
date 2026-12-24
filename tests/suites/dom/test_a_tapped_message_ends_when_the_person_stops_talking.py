"""A message started with one tap ends when the person stops talking, as the button says.

The button went back to idle and the microphone went on recording for eleven more seconds: all of
that was sent as well, the reply waited for it, and a second tap in that time mixed two messages.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.dom.ramp_microphone import (
    RATE,
    assert_whole_ramp,
    decode_speech_band,
    go_live,
    open_ramp_microphone,
    play,
    speak_in_band,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _Deliveries,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

SAID = 16_000
SAID_LATER = 8_000
#: Where the sound that is not part of the first message starts.
LATER = 20_000
#: Every release, by hand too, keeps the next 100 ms, in whole blocks.
TAIL_MS = 120
#: What the clocks of the page and the recorder may differ by.
SLACK = RATE // 10

_WATCH_THE_BUTTON = """() => {
  const mic = document.querySelector("#mic");
  window.__button = [];
  new MutationObserver(() => window.__button.push([mic.getAttribute("aria-pressed"), performance.now()]))
    .observe(mic, {attributes: true, attributeFilter: ["aria-pressed"]});
}"""


def _live(app: AppHarness, producer: str) -> _Deliveries:
    deliveries = _Deliveries(app)
    if producer == "worklet":
        simulate_default_audio_rate(app, RATE)
    open_ramp_microphone(app, producer, in_capture_context=producer == "worklet")
    go_live(app, producer)
    speak_in_band(app)
    app.page.evaluate(_WATCH_THE_BUTTON)
    return deliveries


def _messages(app: AppHarness, deliveries: _Deliveries) -> list[list[int]]:
    """What the server gets of each message, on the channel or posted, in the order it leaves."""
    turns = {turn: samples for turn, samples in wire_turns(app).items() if samples}
    for path, body in deliveries.posted:
        turns[path.rsplit("/", 1)[-1]] = np.frombuffer(body, dtype="<i2").tolist()
    for turn in turns:
        app.receive({"type": "audio_turn_ack", "turn_id": turn, "status": "accepted",
                     "acceptance": "durable_audio", "session_id": "test-session"})
    return [decode_speech_band(samples) for samples in turns.values()]


def _wait_for_messages(app: AppHarness, deliveries: _Deliveries, count: int, within_ms: int) -> list[list[int]]:
    for _ in range(within_ms // 100):
        messages = _messages(app, deliveries)
        if len(messages) >= count:
            return messages
        app.page.wait_for_timeout(100)
    raise AssertionError(f"{len(_messages(app, deliveries))} of {count} messages left within {within_ms} ms")


def _hold_and_talk(app: AppHarness, samples: int, base: int) -> float:
    """Press and hold `#mic`, play the ramp, then release. Returns how long the button showed active."""
    app.page.evaluate("() => { window.__button.length = 0; }")
    box = app.page.locator("#mic").bounding_box()
    assert box is not None
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    app.page.mouse.move(cx, cy)
    app.page.mouse.down()
    try:
        expect(app.page.locator("#mic")).to_have_attribute("aria-pressed", "true", timeout=4_000)
        app.page.wait_for_timeout(100)
        play(app, samples, base)
    finally:
        app.page.mouse.up()
    expect(app.page.locator("#mic")).to_have_attribute("aria-pressed", "false", timeout=4_000)
    [(_, started), (_, stopped)] = cast("list[tuple[str, float]]", app.page.evaluate("() => window.__button"))
    return (stopped - started) * RATE / 1000


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_nothing_after_the_button_went_idle_is_recorded_or_waited_for(app: AppHarness, producer: str) -> None:
    """Reds when the message leaves late, is longer than the button showed, holds what was said
    after it, or lacks any of what was said before."""
    deliveries = _live(app, producer)
    shown = _hold_and_talk(app, SAID, 0)
    app.page.wait_for_timeout(TAIL_MS + 80)
    play(app, SAID_LATER, LATER)

    [message] = _wait_for_messages(app, deliveries, 1, within_ms=2_000)
    assert_whole_ramp(message, 0, SAID)
    assert not [sample for sample in message if sample <= -LATER], "sound from after the end was sent"
    # Pre-roll starts at pointerdown (HOLD_MS = 200 ms before aria-pressed flips true).
    assert len(message) <= shown + (200 + TAIL_MS) * RATE // 1000 + SLACK, (len(message) / RATE, shown / RATE)


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_a_second_hold_soon_after_gives_a_second_whole_message(app: AppHarness, producer: str) -> None:
    deliveries = _live(app, producer)
    _hold_and_talk(app, SAID, 0)
    app.page.wait_for_timeout(500)
    _hold_and_talk(app, SAID_LATER, LATER)

    first, second = _wait_for_messages(app, deliveries, 2, within_ms=3_000)
    assert_whole_ramp(first, 0, SAID)
    assert_whole_ramp(second, LATER, SAID_LATER)
    assert not [sample for sample in first if sample <= -LATER], "the second message is in the first"
    assert not [sample for sample in second if -SAID <= sample < 0], "the first message is in the second"


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_hands_free_silence_endpointing_gives_separate_whole_messages(app: AppHarness, producer: str) -> None:
    """In hands-free mode, silence endpoints each utterance on its own without leaking the next."""
    deliveries = _live(app, producer)
    app.page.locator("#hands-free").click()
    expect(app.page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    app.page.wait_for_timeout(200)

    play(app, SAID, 0)
    [first] = _wait_for_messages(app, deliveries, 1, within_ms=8_000)
    assert_whole_ramp(first, 0, SAID)

    app.page.wait_for_timeout(500)
    play(app, SAID_LATER, LATER)
    first_after, second = _wait_for_messages(app, deliveries, 2, within_ms=8_000)
    assert_whole_ramp(first_after, 0, SAID)
    assert_whole_ramp(second, LATER, SAID_LATER)
    assert not [sample for sample in first_after if sample <= -LATER], "the second message is in the first"
    assert not [sample for sample in second if -SAID <= sample < 0], "the first message is in the second"
