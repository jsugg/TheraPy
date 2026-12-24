"""At most one reply is marked as playing, and it is the one that is heard.

Field, 2026-12-22: after an outage two replies showed the pause sign and moved at once, and
one kept the sign at its end. The page marked every reply it drew while the call's sound
element was open, and an open call is always "playing". The server now names the reply its
voice has reached, and only that one is marked.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Locator, expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_talk_silences_playback import (
    attach,
    bubble,
    expect_idle,
    live_conversation,
    play_archived_reply,
    reply,
)

pytestmark = pytest.mark.dom


def expect_not_marked(item: Locator) -> None:
    expect(item.locator(".voice-wave")).not_to_have_attribute("data-live", "true")
    expect(item.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")


def test_a_reply_whose_sound_waits_is_marked_only_once_it_is_heard(app: AppHarness) -> None:
    """Two replies made during an outage are said one after the other, and the second one's sound
    is ready at once. The end of the first one's speech is told after the second was named.

    Mutations: mark a reply when its sound is ready -> RED; forget who was named when the speech
    before it ends -> RED, the second is heard unmarked."""
    live_conversation(app)
    first, second = bubble(app, 41), bubble(app, 42)
    app.receive(reply(41))
    app.receive(attach(41))
    app.hear_reply(41)
    expect(first.locator(".voice-wave")).to_have_attribute("data-live", "true")

    app.receive({
        "type": "reply_speaking", "phase": "start", "session_id": "test-session", "id": 42,
        "execution_id": "reply-42", "language": "en",
    })
    app.receive(reply(42))
    app.receive(attach(42))
    app.page.wait_for_timeout(300)
    expect(first.locator(".voice-wave")).to_have_attribute("data-live", "true")
    expect_not_marked(second)

    app.receive({
        "type": "reply_speaking", "phase": "sounding", "session_id": "test-session", "id": 42,
        "execution_id": "reply-42",
    })
    app.receive({"type": "presence", "state": "listening"})
    app.receive({"type": "presence", "state": "speaking"})
    expect(second.locator(".voice-wave")).to_have_attribute("data-live", "true")
    expect_not_marked(first)

    app.page.wait_for_timeout(1200)
    app.receive({"type": "presence", "state": "listening"})
    app.receive({"type": "presence", "state": "speaking"})
    expect_not_marked(first)
    expect_not_marked(second)


def test_a_reply_drawn_while_the_call_is_silent_is_not_marked(app: AppHarness) -> None:
    """The call's sound element plays for as long as the call is open, and says nothing. A reply
    from storage and one that comes as text are only drawn. Mutation: take either for the reply
    being said -> RED."""
    live_conversation(app, presence=None)
    app.receive(reply(51))
    app.receive(attach(51))
    app.page.evaluate("""(turn) => { addMessage(turn.role, turn.text, turn.language, turn); }""", {
        "id": 52, "session_id": "test-session", "role": "assistant", "text": "Kept for you.", "language": "en",
        "modality": "voice", "has_audio": True, "audio_duration_ms": 6000,
    })
    expect(app.page.locator(".msg.assistant .voice-wave")).to_have_count(2)
    app.page.wait_for_timeout(500)

    expect_not_marked(bubble(app, 51))
    expect_not_marked(bubble(app, 52))
    assert app.presence == "listening", "the companion seems to speak while nothing is said"



def test_a_stored_message_stops_where_it_is_for_the_reply_being_said(app: AppHarness) -> None:
    """Mutation: leave it playing -> RED, two voices at once and two marks."""
    live_conversation(app)
    earlier = play_archived_reply(app, 61)
    app.receive(reply(62))
    app.receive(attach(62))
    app.hear_reply(62)

    expect(bubble(app, 62).locator(".voice-wave")).to_have_attribute("data-live", "true")
    expect_not_marked(earlier)
    assert app.page.evaluate("() => [...document.querySelectorAll('audio[hidden]')].every(a => a.paused)")
    assert app.page.evaluate("() => document.getElementById('bot-audio').muted") is False

    app.receive({"type": "presence", "state": "listening"})
    app.page.wait_for_timeout(1200)
    expect_idle(bubble(app, 62))
    earlier.locator(".play-button").click()
    app.page.wait_for_function(
        "() => [...document.querySelectorAll('audio[hidden]')].some(a => !a.paused && a.currentTime > 1.2)"
    )
