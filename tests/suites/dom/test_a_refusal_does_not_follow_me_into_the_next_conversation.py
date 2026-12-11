"""What the companion says about one conversation stays in that conversation.

A reply can arrive late: the owner gives up on a message and starts a fresh
conversation, and then the answer to the abandoned turn arrives and would land
in the conversation they have just opened, which has nothing to do with it.

The client already holds turn states to this rule — a state in flight when the
peer was replaced must not land on whatever turn is current now. What the
companion says out loud is no different, and this file holds it to the same one.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]

#: A late reply to a turn in the conversation the owner left.
LATE_REPLY = "That sounds like a long day. What happened?"


def _live(app: AppHarness) -> None:
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def _what_the_companion_said(app: AppHarness) -> list[str]:
    """Every assistant bubble on screen, in order.

    Read as written rather than compared exactly: a bubble carries the
    companion's name as well as its words, and a test that insists on the
    words alone breaks the day somebody renames Luna.
    """
    return [
        text.strip() for text in app.page.locator(".msg.assistant").all_text_contents()
    ]


def _i_am_quoted_as_saying(app: AppHarness, text: str, *, peer: str) -> None:
    """The server echoing back what it made of a recording of mine."""
    app.receive(
        {
            "type": "transcript",
            "role": "user",
            "modality": "voice",
            "language": "en",
            "text": text,
            "pc_id": peer,
        }
    )


def _everything_on_screen(app: AppHarness) -> list[str]:
    """Every bubble, mine and the companion's both."""
    return [text.strip() for text in app.page.locator(".msg").all_text_contents()]


def _the_companion_says(app: AppHarness, text: str, *, peer: str) -> None:
    """One spoken reply arriving from a named conversation."""
    app.receive(
        {
            "type": "transcript",
            "role": "assistant",
            "language": "en",
            "text": text,
            "pc_id": peer,
        }
    )


def test_a_refusal_decided_after_i_moved_on_does_not_follow_me(
    app: AppHarness,
) -> None:
    """The point: my new conversation does not open with a reply to my old one."""
    _live(app)
    abandoned = app.peer_id()

    app.page.evaluate("() => { disconnectConversation(); }")
    _live(app)

    _the_companion_says(app, LATE_REPLY, peer=abandoned)

    shown = _what_the_companion_said(app)
    assert not any(LATE_REPLY in bubble for bubble in shown), (
        f"I gave up on a message and started a new conversation, and the "
        f"companion opened it by answering the old one: {shown!r}"
    )


def test_the_companion_still_answers_the_conversation_i_am_in(
    app: AppHarness,
) -> None:
    """The point: the guard above must not cost me the answers I am waiting for.

    A rule that drops what does not belong is one mistake away from dropping
    everything, and the failure would be the quietest possible one: a companion
    that hears and answers and whose answers never appear. So the ordinary case
    is held here, right next to the exception, where nobody can tighten one
    without seeing the other.
    """
    _live(app)

    _the_companion_says(app, "I'm with you. What's on your mind?", peer=app.peer_id())

    shown = _what_the_companion_said(app)
    assert any("What's on your mind?" in bubble for bubble in shown), (
        f"the companion answered the conversation I am sitting in and I was "
        f"shown {shown!r}"
    )


def test_what_i_said_in_the_last_conversation_does_not_appear_in_this_one(
    app: AppHarness,
) -> None:
    """The point: the new conversation starts empty, including of my own words.

    The companion's replies are not the only thing that arrives late. The
    server also echoes back what it made of a recording — that is where the
    words under the owner's own bubble come from — and a decode that finishes
    after they have given up and started again puts a sentence they spoke into
    the last conversation at the top of the new one.

    It reads worse than the stray reply, if anything: the owner is looking at
    a conversation they have not said anything in yet, and it already has them
    saying something.
    """
    _live(app)
    abandoned = app.peer_id()

    app.page.evaluate("() => { disconnectConversation(); }")
    _live(app)

    _i_am_quoted_as_saying(app, "I had a long day.", peer=abandoned)

    shown = _everything_on_screen(app)
    assert not any("I had a long day." in bubble for bubble in shown), (
        f"I started a new conversation and it opened with something I said in "
        f"the one I walked out of: {shown!r}"
    )


def test_the_conversation_i_left_does_not_reappear_in_the_one_i_opened(
    app: AppHarness,
) -> None:
    """The point: a new conversation stays empty, whatever the old one sends late.

    When a client reports ready the server replies with the whole state of the
    conversation — and the client does not merge it, it *replaces* what is on
    screen with it, which is right for a reload and a reconnect. It is exactly
    wrong for a reply that arrives from the connection the owner has just
    walked away from: the conversation they opened a moment ago is wiped and
    refilled with the one they left, turns and all.

    That is the same rule as everything else on this wire, applied to the one
    message that carries a whole transcript rather than a single line, which is
    why it puts back more than one bubble when it goes wrong.
    """
    _live(app)
    abandoned = app.peer_id()

    app.page.evaluate("() => { disconnectConversation(); }")
    _live(app)

    app.receive(
        {
            "type": "session",
            "pc_id": abandoned,
            "session_id": "the-one-I-walked-out-of",
            "resumed": True,
            "turns": [
                {"role": "user", "text": "I had a long day.", "language": "en"},
                {"role": "assistant", "text": "Tell me about it.", "language": "en"},
            ],
        }
    )

    shown = _everything_on_screen(app)
    assert shown == [], (
        f"I opened a new conversation and the one I had left was put back into "
        f"it, whole: {shown!r}"
    )


def test_a_slow_read_of_my_last_conversation_does_not_fill_my_new_one(
    app: AppHarness,
) -> None:
    """The point: a conversation I opened, then left, cannot land in the next one.

    Opening a conversation reads it from the server, and reading takes as long
    as it takes. The owner does not wait politely: they tap a conversation,
    nothing appears for a second, they change their mind and ask for a new one
    — and the read they abandoned finishes afterwards and renders into the
    blank conversation they are now sitting in, whole.

    The client already knew to drop a read the owner had moved on from. It
    decided that by looking for a live peer, which a conversation still in the
    middle of connecting does not have yet, so the entire connecting window —
    the exact window this happens in, because the tap that abandoned the read
    is the tap that started connecting — was unguarded.
    """
    app.hang("/api/sessions/the-one-I-walked-out-of")
    app.page.evaluate("() => { void readConversation('the-one-I-walked-out-of'); }")

    # Held too, and answered second. This is not staging an unlikely order: the
    # peer id the client checks for arrives *in* the offer answer, so the whole
    # of connecting is time in which it has none — and connecting is the slow
    # part, which is why the read comes back first.
    app.hang("/api/offer")
    app.begin_conversation()

    app.answer_held(
        "/api/sessions/the-one-I-walked-out-of",
        {
            "session": {"title": "the one I walked out of", "persona": None},
            "turns": [
                {"role": "user", "text": "I had a long day.", "language": "en"},
                {"role": "assistant", "text": "Tell me about it.", "language": "en"},
            ],
        },
    )
    app.answer_held("/api/offer", app.api["/api/offer"])
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")

    shown = _everything_on_screen(app)
    assert shown == [], (
        f"I gave up on opening one conversation and asked for a new one, and "
        f"the one I gave up on was put into it: {shown!r}"
    )
