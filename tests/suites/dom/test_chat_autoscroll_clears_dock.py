"""The newest message is never left behind the dock.

Seen on an Android phone: at the end of the transcript, a just-sent bubble
("É uma boa pergunta essa", typed and spoken alike) sat half under the bar with
the record button until the owner scrolled it up by hand. The transcript was
scrolled to its end when the bubble was added, and then the bubble or the
transcript's box changed: the composer leaves typing mode and the dock grows,
the server's echo adds a language divider above it, companion.js attaches the
waveform and the assistant chip a moment later. Each change after that one
scroll pushed the end below the dock.

These follow the transcript through those changes while the owner is at its
end, and check that a reply does not pull an owner who scrolled up to read.
"""

from __future__ import annotations

from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

SESSION = "test-session"
PT_LINE = "É uma boa pergunta essa"
PEAKS = [0.12, 0.44, 0.81, 0.33, 0.9, 0.27, 0.6, 0.15, 0.72, 0.5, 0.38, 0.66]
BREATHING_PX = 8


def _live_at_the_end_of_a_long_conversation(app: AppHarness, width: int) -> None:
    app.page.set_viewport_size({"width": width, "height": 800})
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate(
        """() => {
            for (let i = 0; i < 16; i += 1) {
                addMessage(i % 2 ? 'assistant' : 'user',
                    'Earlier line ' + i + ' that takes a little room on a phone screen.', 'en');
            }
            const chat = document.getElementById('chat');
            chat.scrollTop = chat.scrollHeight;
        }"""
    )
    _settle(app)
    scroll = _measure(app)
    assert cast("float", scroll["maxScroll"]) > 400, (
        f"the transcript does not scroll: {scroll}"
    )
    assert cast("float", scroll["fromEnd"]) <= 1, (
        f"not at the end before the turn: {scroll}"
    )


def _settle(app: AppHarness) -> None:
    app.page.evaluate(
        "() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))"
    )
    app.page.wait_for_timeout(300)


def _measure(app: AppHarness) -> dict[str, object]:
    return app.page.evaluate(
        """() => {
            const chat = document.getElementById('chat');
            const msgs = chat.querySelectorAll('.msg');
            const last = msgs[msgs.length - 1].getBoundingClientRect();
            const dock = document.getElementById('composer').getBoundingClientRect();
            return {
                text: msgs[msgs.length - 1].textContent.slice(0, 60),
                lastBottom: last.bottom,
                dockTop: dock.top,
                scrollTop: chat.scrollTop,
                maxScroll: chat.scrollHeight - chat.clientHeight,
                fromEnd: chat.scrollHeight - chat.clientHeight - chat.scrollTop,
            };
        }"""
    )


def _assert_clear_of_the_dock(app: AppHarness, moment: str) -> None:
    found = _measure(app)
    bottom = cast("float", found["lastBottom"])
    dock_top = cast("float", found["dockTop"])
    assert bottom + BREATHING_PX <= dock_top, (
        f"{moment}: the newest bubble's bottom ({bottom:.1f}) is not clear of the "
        f"dock's top ({dock_top:.1f}): {found}"
    )


@pytest.mark.parametrize("width", [360, 1280])
def test_a_typed_message_clears_the_dock(app: AppHarness, width: int) -> None:
    _live_at_the_end_of_a_long_conversation(app, width)

    app.type_message(PT_LINE)
    _settle(app)
    _assert_clear_of_the_dock(app, "after sending and the composer closing")

    app.receive(
        {
            "type": "transcript",
            "role": "user",
            "text": PT_LINE,
            "language": "pt",
            "session_id": SESSION,
        }
    )
    _settle(app)
    _assert_clear_of_the_dock(app, "after the echo named its language")


@pytest.mark.parametrize("width", [360, 1280])
def test_a_spoken_message_clears_the_dock(app: AppHarness, width: int) -> None:
    _live_at_the_end_of_a_long_conversation(app, width)

    app.receive(
        {
            "type": "transcript_audio",
            "role": "user",
            "modality": "voice",
            "text": PT_LINE,
            "language": "pt",
            "id": 41,
            "session_id": SESSION,
            "has_audio": True,
            "peaks": PEAKS,
            "audio_duration_ms": 2400,
        }
    )
    _settle(app)
    assert app.page.locator("#chat .msg.user .voice-wave").count() == 1
    _assert_clear_of_the_dock(app, "after the spoken bubble drew its waveform")

    turn: dict[str, object] = {
        "role": "user",
        "modality": "voice",
        "text": "E depois disso eu fiquei pensando nela o dia todo.",
        "language": "pt",
        "id": 42,
        "session_id": SESSION,
    }
    app.receive({**turn, "type": "transcript"})
    app.receive(
        {
            **turn,
            "type": "transcript_audio",
            "has_audio": True,
            "peaks": PEAKS,
            "audio_duration_ms": 3100,
        }
    )
    _settle(app)
    _assert_clear_of_the_dock(app, "after the words were upgraded to a waveform")


@pytest.mark.parametrize("width", [360, 1280])
def test_a_growing_reply_stays_clear_of_the_dock(app: AppHarness, width: int) -> None:
    _live_at_the_end_of_a_long_conversation(app, width)

    turn: dict[str, object] = {
        "role": "assistant",
        "text": "Parece que",
        "language": "en",
        "id": 51,
        "session_id": SESSION,
    }
    app.receive({**turn, "type": "transcript"})
    _settle(app)
    _assert_clear_of_the_dock(app, "after the reply landed")

    for _ in range(6):
        app.page.evaluate(
            """() => {
                const msgs = document.querySelectorAll('#chat .msg.assistant');
                msgs[msgs.length - 1].append(' essa pergunta ficou com você por um bom tempo,');
            }"""
        )
        app.page.wait_for_timeout(40)
    _settle(app)
    _assert_clear_of_the_dock(app, "after the reply grew line by line")

    app.receive(
        {
            **turn,
            "type": "transcript_audio",
            "has_audio": True,
            "peaks": PEAKS,
            "audio_duration_ms": 5200,
        }
    )
    _settle(app)
    _assert_clear_of_the_dock(app, "after the reply drew its waveform")


def test_a_reply_does_not_pull_an_owner_reading_earlier_lines(app: AppHarness) -> None:
    _live_at_the_end_of_a_long_conversation(app, 360)
    app.page.evaluate("() => { document.getElementById('chat').scrollTop = 0; }")
    _settle(app)

    app.receive(
        {
            "type": "transcript_audio",
            "role": "assistant",
            "modality": "voice",
            "text": "A reply that arrives while you read.",
            "language": "en",
            "id": 61,
            "session_id": SESSION,
            "has_audio": True,
            "peaks": PEAKS,
            "audio_duration_ms": 2000,
        }
    )
    _settle(app)

    found = _measure(app)
    assert cast("float", found["scrollTop"]) <= 1, (
        f"the reply pulled the owner away from what they were reading: {found}"
    )
