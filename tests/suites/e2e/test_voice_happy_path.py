"""The ten seconds that decide whether this app works at all.

Open it, start a conversation, press the microphone, say something, get an
answer. Every other test in this repo picks up somewhere after that: they
dispatch ``therapy:voice-start`` straight at the document, which means the
button itself — the only part the owner ever touches — has never once been
pressed under test. A gesture that produces four turns instead of one, or a
turn nothing ever answers, would sail through the whole suite and fail in the
owner's hand on the first try.

So this file walks in through the front door: the real "New conversation"
control, a real mouse press on the halo, a real server, a real peer
connection. Nothing here mocks the transport, the dock, or the pipeline.
If this file is green and the app is broken, this file is wrong.

One honest limit, named rather than papered over: the server this runs against
still starts in test mode, where the audio stages are stand-ins. So the turn
travels the real wire but nothing listens to it yet. The assertions below are
therefore about delivery and confirmation, not about words — proving a spoken
sentence comes back as text needs the real pipeline, and belongs in its own
file.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import pytest
from playwright.sync_api import Page, expect

from tests.suites.e2e.voice_helpers import V62_CAPTURE_PROBE

pytestmark = pytest.mark.e2e

# What the owner is willing to stare at. Longer than this and the app is broken
# as far as anyone holding it is concerned, so the test should say so quickly
# rather than politely waiting out a minute of "connecting…".
CONNECT_BUDGET_MS = 8_000
# A press long enough to latch as a hold (the dock waits HOLD_MS = 200 to tell
# a hold from a tap), plus room to be speaking through it.
HOLD_SETTLE_MS = 260
SPEAKING_MS = 1_200
# Being told the recording arrived is not thinking — it is the server saying it
# has what I sent, which it knows the moment the last chunk lands. If that takes
# longer than a couple of seconds the phone has already started sending the
# whole message again, so this budget is deliberately far too short to hide it.
RECEIPT_BUDGET_MS = 5_000
# And being told what became of it. Longer, because it waits out whatever the
# server is doing about the turn — but well under the minute the old fixed
# backstop took, which is the regression this number exists to catch.
ANSWER_BUDGET_MS = 20_000


def _probe(page: Page) -> None:
    """Record every data-channel message in both directions, unchanged.

    Reaching past the screen like this is a deliberate exception, not the
    house style: whether the server confirmed a turn is simply not rendered
    anywhere, and a bubble that has not yet cleared cannot tell you if the
    confirmation was late, wrong, or never sent.
    """
    page.add_init_script(
        """
        window.__sent = [];
        window.__received = [];
        const create = RTCPeerConnection.prototype.createDataChannel;
        RTCPeerConnection.prototype.createDataChannel = function (...args) {
          const channel = create.apply(this, args);
          const send = channel.send.bind(channel);
          channel.send = (data) => {
            try { window.__sent.push(JSON.parse(data)); } catch (e) {}
            return send(data);
          };
          channel.addEventListener('message', (event) => {
            try { window.__received.push(JSON.parse(event.data)); } catch (e) {}
          });
          return channel;
        };
        """ + V62_CAPTURE_PROBE
    )


def _start_new_conversation(page: Page, server: str) -> None:
    """Open the app and start a conversation, through the controls the owner uses.

    Not a shortcut through the microphone: tapping the halo to get started is a
    tap, which latches listening on — a different path entirely from the one a
    person takes, and one that quietly leaves a turn open behind the test.
    """
    page.goto(f"{server}/")
    # On a narrow screen the conversations live behind the hamburger; on a wide
    # one the same list stands docked and the hamburger is deliberately gone.
    # Either way "New conversation" is the control being reached for.
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()


def _expect_connected(page: Page) -> None:
    """Wait for the app to say, in as many words, that it is listening."""
    expect(page.locator("#status")).to_have_text("listening", timeout=CONNECT_BUDGET_MS)


def _press_and_hold(page: Page, milliseconds: int) -> None:
    """Press the microphone, keep talking, let go — one ordinary voice message.

    A real mouse press, so the events carry ``isTrusted`` and pointer capture
    behaves. Synthesising the pointer events by hand was its own small lie:
    the whole reason this file exists is that the suite was testing events
    instead of the button.
    """
    box = page.locator("#mic").bounding_box()
    assert box is not None, "the microphone button was not on screen to press"
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.wait_for_timeout(milliseconds)
    page.mouse.up()


def _audio_turns(page: Page) -> list[Mapping[str, object]]:
    """Every reliable voice message the page put on the wire, in order."""
    return cast(
        "list[Mapping[str, object]]",
        page.evaluate(
            "() => window.__sent.filter((m) => m && m.type === 'audio_turn')"
        ),
    )


def _turn_ids(page: Page) -> list[str]:
    """The distinct message ids the page opened, in the order it opened them."""
    return cast(
        "list[str]",
        page.evaluate(
            """() => window.__sent
                .filter((m) => m && m.type === 'audio_turn' && m.phase === 'begin')
                .map((m) => m.turn_id)"""
        ),
    )


def test_opening_the_app_and_starting_a_conversation_connects(
    webrtc_page: Page, e2e_server: str
) -> None:
    """The point: I open the app, start talking to it, and it is there.

    Everything else in this file — every turn, every confirmation, every
    bubble — is downstream of this one fact, so it is worth asserting on its
    own and worth failing fast. When this breaks, the app is not slow or
    degraded: from the owner's side it simply does not work, and no amount of
    waiting changes that.
    """
    page = webrtc_page
    _start_new_conversation(page, e2e_server)

    _expect_connected(page)


def test_one_press_of_the_button_sends_exactly_one_voice_message(
    webrtc_page: Page, e2e_server: str
) -> None:
    """The point: I pressed once and said one thing, so I sent one message.

    A gesture that opens several messages splits one sentence across them, and
    each fragment is answered on its own or not at all — which is what the
    owner sees as a column of identical waiting bubbles from a single press.
    """
    page = webrtc_page
    _probe(page)
    _start_new_conversation(page, e2e_server)
    _expect_connected(page)

    _press_and_hold(page, HOLD_SETTLE_MS + SPEAKING_MS)
    # The message is on the wire once its `end` is and no stop is still owed.
    page.wait_for_function(
        """() => window.__sent.some(
            (m) => m && m.type === 'audio_turn' && m.phase === 'end'
          ) && stoppingTurns.length === 0
            && (!window.__v62CaptureProbe?.workers
              || window.__v62CaptureProbe.ledgerPending().length === 0)""",
        timeout=RECEIPT_BUDGET_MS,
    )

    ids = _turn_ids(page)
    assert len(ids) == 1, (
        f"I pressed the button once and it sent {len(ids)} separate messages"
    )
    ends = [m for m in _audio_turns(page) if m.get("phase") == "end"]
    assert len(ends) == 1, (
        f"my one voice message was closed {len(ends)} times on the wire"
    )


def test_a_voice_message_i_send_is_confirmed_by_the_server(
    webrtc_page: Page, e2e_server: str
) -> None:
    """The point: I am told what became of the message I just spoke.

    Until the server answers a turn the client keeps holding it and the bubble
    reads "waiting for the connection". An answer that never arrives is
    indistinguishable, from the owner's side, from an app that does not work —
    and it is the failure they actually hit.

    Both confirmations are asserted, because they answer different questions
    and the owner needs both. The receipt has to be immediate — it is what
    stops the phone sending the whole recording again and stops the screen
    blaming a connection that has just done its job. The verdict is what lets
    the message go, and it has to arrive while they still care.

    Which verdict it is, is not asserted: this server runs with the audio
    stages stood in for, so nothing is ever transcribed and "unheard" is the
    honest answer. Teaching the stand-in to invent words would be the kind of
    green that let the app ship broken. Whether real speech comes back as text
    belongs to the lane with a real pipeline behind it.
    """
    page = webrtc_page
    _probe(page)
    _start_new_conversation(page, e2e_server)
    _expect_connected(page)

    _press_and_hold(page, HOLD_SETTLE_MS + SPEAKING_MS)

    # Durable acceptance: the receipt is the `accepted` ACK the moment the
    # recording is stored; the verdict is the later outcome for that turn.
    page.wait_for_function(
        "() => window.__received.some((m) => m && m.type === 'audio_turn_ack')",
        timeout=RECEIPT_BUDGET_MS,
    )
    acks = cast(
        "list[Mapping[str, object]]",
        page.evaluate(
            "() => window.__received.filter((m) => m && m.type === 'audio_turn_ack')"
        ),
    )
    (sent_id,) = _turn_ids(page)
    assert [a.get("turn_id") for a in acks] == [sent_id], (
        "the server confirmed a recording other than the one I sent"
    )
    assert acks[0].get("status") == "accepted", (
        f"my recording was not received: {acks[0].get('status')!r}"
    )

    page.wait_for_function(
        "() => window.__received.some((m) => m && m.type === 'audio_turn_outcome')",
        timeout=ANSWER_BUDGET_MS,
    )
    outcomes = cast(
        "list[Mapping[str, object]]",
        page.evaluate(
            "() => window.__received.filter((m) => m && m.type === 'audio_turn_outcome')"
        ),
    )
    assert [o.get("turn_id") for o in outcomes] == [sent_id], (
        "the server settled a message other than the one I sent"
    )
    status = outcomes[0].get("status")
    assert isinstance(status, str), f"my message's verdict had no status: {status!r}"
    assert status not in {"", "pending_transcription", "transcribing"}, (
        f"my message got an answer that settles nothing: {status!r}"
    )


def test_no_waiting_bubble_is_left_on_screen_after_i_speak(
    webrtc_page: Page, e2e_server: str
) -> None:
    """The point: after I speak, nothing is left saying it is still waiting.

    This is the screenshot the owner sends when the app is broken: bubbles that
    say "waiting for the connection" and never stop saying it.
    """
    page = webrtc_page
    _start_new_conversation(page, e2e_server)
    _expect_connected(page)

    _press_and_hold(page, HOLD_SETTLE_MS + SPEAKING_MS)

    pending = page.locator(".msg[data-voice-pending]")
    expect(pending).to_have_count(0, timeout=ANSWER_BUDGET_MS)
