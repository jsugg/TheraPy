"""A message held with a key is sent when the window loses the focus, as one held with the mouse is.

The browser reports no key release to a window without the focus, and everything said until
then was dropped without a word. Real browser, real v62 app and worker, on both producers.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.dom.ramp_microphone import (
    MARGIN_SAMPLES,
    RATE,
    assert_whole_ramp,
    go_live,
    open_ramp_microphone,
    play,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _Deliveries,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

SESSION = "test-session"
SAID = 24_000
#: How far past its release a turn may run: the margin, the frame it ends in and whole blocks.
CUT_SAMPLES = MARGIN_SAMPLES + 320
#: What the clocks of the press, the loss of focus and the recorder may differ by.
SLACK = RATE // 10


def _now(app: AppHarness) -> float:
    return cast("float", app.page.evaluate("() => performance.now()"))


def _left_the_page(app: AppHarness, deliveries: _Deliveries) -> dict[str, list[int]]:
    """Each message's sound as the server gets it: posted whole, or on the channel."""
    turns = {turn: samples for turn, samples in wire_turns(app).items() if samples}
    for url, body in deliveries.posted:
        turns[url.rsplit("/", 1)[-1].split("?", 1)[0]] = np.frombuffer(body, dtype="<i2").tolist()
    return turns


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
@pytest.mark.parametrize("key", [" ", "Enter"])
def test_what_was_said_until_then_is_sent_whole_and_answered(
    app: AppHarness, producer: str, key: str
) -> None:
    """Reds when nothing is sent, when the sound lacks its start, has a gap or an insert, runs
    shorter or longer than the key was held, or when the message or its reply is not shown."""
    deliveries = _Deliveries(app)
    if producer == "worklet":
        simulate_default_audio_rate(app, 16_000)
    open_ramp_microphone(app, producer, in_capture_context=producer == "worklet")
    go_live(app, producer)
    mic = app.page.locator("#mic")
    mic.focus()
    pressed = _now(app)
    app.page.keyboard.down(key)
    wait_for_phase(app, "begin")
    play(app, SAID, 0)
    app.page.wait_for_function(
        "until => window.__rampMic.context.currentTime >= until",
        arg=app.page.evaluate("() => window.__rampMic.context.currentTime") + SAID / RATE + 0.3,
    )

    mic.evaluate("button => { button.blur(); window.dispatchEvent(new Event('blur')); }")
    lost = _now(app)
    expect(mic).to_have_attribute("aria-pressed", "false")
    app.page.keyboard.up(key)
    wait_for_phase(app, "end")
    app.page.wait_for_timeout(500)

    [(turn, samples)] = _left_the_page(app, deliveries).items()
    assert_whole_ramp(samples, 0, SAID)
    held = (lost - pressed) * RATE / 1000
    assert held - SLACK - RATE // 4 <= len(samples) <= held + CUT_SAMPLES + SLACK, (len(samples), held)

    shown = app.page.locator("#chat .msg")
    expect(shown).to_have_count(1)
    app.receive({"type": "audio_turn_ack", "turn_id": turn, "status": "accepted",
                 "acceptance": "durable_audio", "session_id": SESSION})
    app.receive({"type": "transcript", "role": "user", "id": 1, "modality": "voice", "turn_id": turn,
                 "language": "en", "text": "What I said before the window changed.", "session_id": SESSION})
    app.receive({"type": "transcript", "role": "assistant", "id": 2, "language": "en",
                 "text": "I heard all of it.", "session_id": SESSION})
    expect(shown).to_have_count(2)
    expect(shown.nth(0)).to_contain_text("What I said before the window changed.")
    expect(shown.nth(1)).to_contain_text("I heard all of it.")
