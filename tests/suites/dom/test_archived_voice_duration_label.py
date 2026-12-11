"""The label on a voice message reads the captured duration and sits inside its bubble.

The message is the one the server sends once a voice turn is stored: the 10555 ms
capture from tests/suites/integration/test_archived_voice_is_the_captured_audio.py,
its `audio_duration_ms` read back from the archived WAV.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

CAPTURED_MS = 10_555


@pytest.mark.parametrize("width", [320, 414])
def test_a_stored_voice_message_shows_its_captured_duration_inside_its_bubble(
    app: AppHarness, width: int,
) -> None:
    """Observation: the label's text and its box against the label row's, the bubble's
    and the viewport's, once the transcript is shown. Reddening values: the label of
    an archive with inserted silence (11555 ms reads 0:12), a label wider than its
    bubble."""
    app.page.set_viewport_size({"width": width, "height": 800})
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.receive({
        "type": "transcript",
        "role": "user",
        "modality": "voice",
        "language": "en",
        "text": "I wanted to tell you about my week",
        "turn_id": "archive-fidelity-scheduler",
        "id": 41,
        "session_id": "test-session",
        "has_audio": True,
        "audio_duration_ms": CAPTURED_MS,
    })
    bubble = app.page.locator(".msg.user").last
    label = bubble.locator(".voice-duration")
    expect(label).to_have_text("0:11")
    overflow = label.evaluate("""label => {
        const box = (node) => node.getBoundingClientRect();
        const inside = (inner, outer) => ({
            left: outer.left - inner.left, right: inner.right - outer.right,
            top: outer.top - inner.top, bottom: inner.bottom - outer.bottom,
        });
        const own = box(label);
        return {
            row: inside(own, box(label.closest(".voice-wave-row"))),
            bubble: inside(own, box(label.closest(".msg"))),
            viewport: inside(own, {left: 0, top: 0, right: innerWidth, bottom: innerHeight}),
            width: own.width,
        };
    }""")
    assert overflow["width"] > 0, "the label is not drawn"
    for container in ("row", "bubble", "viewport"):
        sides = overflow[container]
        assert all(value <= 0.5 for value in sides.values()), (
            f"at {width} px the label sticks out of its {container}: {sides}"
        )
