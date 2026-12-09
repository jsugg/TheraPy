"""A conversation I started fresh is still the one I am in after a blip.

An empty conversation has no name yet. The server files one only once something
has been said in it, so the answer to "start me a new one" carries
`session_id: null` — there is genuinely nothing to hand back. The client stores
that as "no conversation open", and every reconnect after it falls back to
`resumableSessionId`: last night's conversation, the one the owner had just
chosen to leave.

So the owner taps "New conversation", the connection blips once, and without a
word they are put back in yesterday's conversation with yesterday's messages on
screen. Anything they say next is filed there. Seen in the browser lane on
2026-07-27: a blank new conversation that came back holding one message nobody
in it had said.

The server does say which conversation it opened — the pipeline mints an id for
a fresh one straight away and sends it down the channel the moment the client
reports ready. The client has simply never listened to it, because by then it
has already rendered the (empty) transcript and stops reading.

These tests hold the promise the button makes — the conversation I asked for is
the conversation I am still in — and the inverse, because a client that answered
every reconnect with "start another new one" would pass the first two and lose
the owner's place every time the network hiccuped mid-sentence.
"""

from __future__ import annotations

import json
from itertools import count
from typing import cast
from urllib.parse import parse_qs, urlparse

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import DEFAULT_API, AppHarness
from therapy.voice.protocol import session_state_message

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]

LAST_NIGHT = "last-night"
LAST_NIGHT_TURNS: list[dict[str, object]] = [
    {
        "role": "user",
        "text": "I had a long day",
        "language": "en",
        "modality": "voice",
    },
]


class _Server:
    """The part of the server these tests are about: which conversation it opens.

    A stand-in for `resolve_session` and the pipeline's own resume decision,
    and faithful to the one detail the whole file turns on — a conversation
    nobody has said anything in yet is not stored, so it cannot be asked for
    by name and no answer can hand its name back. A fixture that invented an
    id for a fresh conversation would paper over the defect exactly.
    """

    def __init__(self) -> None:
        self.stored: dict[str, list[dict[str, object]]] = {LAST_NIGHT: LAST_NIGHT_TURNS}
        self.asked: list[str] = []
        """Every offer URL, in order — which conversation was asked for."""
        self._peers = count(1)
        self._fresh = count(1)
        self._opened = ""
        self._resumed = False
        self._turns: list[dict[str, object]] = []
        self._owns_unstored = False
        self._owner_generation: str | None = None

    def keep_unstored_conversations_open(self) -> None:
        """Answer an offer for a conversation this server opened but has not stored
        as the server does since the loop owns it (`resolve_session`'s ephemeral
        session): its id, resumed, no turns, under an owner generation."""
        self._owns_unstored = True

    def answer_offers(self, app: AppHarness) -> None:
        """Serve `/api/offer` from here, and make this the conversation to resume."""
        app.api["/api/resumable"] = {"session_id": LAST_NIGHT}
        app.page.route("**/api/offer*", self._answer)

    def _answer(self, route: Route) -> None:
        url = route.request.url
        self.asked.append(url)
        query = parse_qs(urlparse(url).query)
        explicit = query.get("session", [""])[0]
        fresh_requested = query.get("new_session", [""])[0] == "1"
        if explicit:
            owned = self._owns_unstored and explicit == self._opened
            resolved = explicit if explicit in self.stored or owned else None
        elif fresh_requested:
            resolved = None
        else:
            resolved = LAST_NIGHT if LAST_NIGHT in self.stored else None
        self._resumed = resolved is not None
        self._turns = self.stored.get(resolved or "", [])
        self._owner_generation = "1" if self._owns_unstored and resolved else None
        # A connection is not yet a conversation, so an unstored one is opened
        # under an id the server keeps to itself until the first turn lands.
        self._opened = resolved or f"fresh-{next(self._fresh)}"
        route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(
                {
                    **DEFAULT_API["/api/offer"],
                    "pc_id": f"test-pc-{next(self._peers)}",
                    "session_id": resolved,
                    "turns": self._turns,
                    # As `session_state_message` answers: resumed only with turns.
                    "resumed": self._resumed and bool(self._turns),
                    **(
                        {"owner_generation": self._owner_generation}
                        if self._owner_generation
                        else {}
                    ),
                }
            ),
        )

    def say_which_conversation_this_is(self, app: AppHarness) -> None:
        """What the pipeline sends down the channel when the client reports ready."""
        app.receive(
            dict(
                session_state_message(
                    self._opened, self._resumed, self._turns, persona="luna"
                )
            )
        )


@pytest.fixture
def server() -> _Server:
    return _Server()


def _carrying(app: AppHarness, server: _Server) -> None:
    """Take the newest peer to a channel that is carrying, and hear the server out."""
    app.drive("connected")
    app.open_channel()
    server.say_which_conversation_this_is(app)


def _i_start_a_new_conversation(app: AppHarness, server: _Server) -> None:
    """Through the button, which is the whole of what the owner does."""
    app.page.evaluate("() => document.getElementById('session-new').click()")
    app.await_connection_attempt()
    _carrying(app, server)


def _i_come_back_to_last_night(app: AppHarness, server: _Server) -> None:
    """Reconnect to the conversation there is to come back to, as arriving does."""
    app.page.evaluate(
        "() => { startConversation().catch(observeConnectionRejection); }"
    )
    app.await_connection_attempt()
    _carrying(app, server)


def _the_recovery_builds_the_next_connection(app: AppHarness, before: int) -> None:
    """Fire the retry the client scheduled, and wait for the peer it builds."""
    app.page.wait_for_function(
        "() => window.Reconnect.recovering === true", timeout=1000
    )
    delay_ms = cast(float, app.page.evaluate("() => window.Reconnect.DELAYS_MS[0]"))
    app.fast_forward(delay_ms / 1000)
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count", arg=before, timeout=8000
    )
    app.await_connection_attempt()


def _the_connection_drops_and_is_rebuilt(app: AppHarness, server: _Server) -> None:
    """One blip: the peer fails and the client's own recovery builds the next one."""
    before = cast(int, app.page.evaluate("() => window.__rtc.peers.length"))
    app.drive("failed")
    _the_recovery_builds_the_next_connection(app, before)
    _carrying(app, server)


def test_a_blip_in_a_new_conversation_does_not_ask_for_the_old_one(
    app: AppHarness, server: _Server
) -> None:
    """The point: the conversation I asked for is the one it reconnects to.

    Decided in the request, before anything is rendered: an offer that names
    last night's conversation has already put me back in it, whatever the
    screen does next.
    """
    server.answer_offers(app)
    _i_start_a_new_conversation(app, server)

    _the_connection_drops_and_is_rebuilt(app, server)

    assert len(server.asked) == 2, "the connection did not drop and come back once"
    assert f"session={LAST_NIGHT}" not in server.asked[-1], (
        "I started a new conversation, the connection blipped, and the app asked "
        "for the one I had just left"
    )
    assert (
        "new_session=1" in server.asked[-1] or "session=fresh-" in server.asked[-1]
    ), (
        "the app came back without saying which conversation it was in, which is "
        "how the server hands it last night's"
    )


def test_a_new_conversation_whose_channel_never_carried_is_still_the_one_i_asked_for(
    app: AppHarness, server: _Server
) -> None:
    """The point: the name arriving late is not the same as it never arriving.

    Taking the id off the channel fixes this everywhere the channel opens. It
    never opening is the other half, and it is the half the owner meets on a
    bad connection: the peer answers, the channel dies before it carries a
    word, and there has been nothing to learn the conversation's name from. The
    app still knows what the owner asked for, and asking for it again is the
    whole remedy.
    """
    server.answer_offers(app)
    before = cast(int, app.page.evaluate("() => window.__rtc.peers.length"))
    app.page.evaluate("() => document.getElementById('session-new').click()")
    app.await_connection_attempt()
    app.drive("connected")

    app.close_channel()  # it never carried anything, so it never said its name
    _the_recovery_builds_the_next_connection(app, before + 1)

    assert f"session={LAST_NIGHT}" not in server.asked[-1], (
        "the new conversation's channel died before it said its name, so the app "
        "put me back in the one I had just left"
    )


def test_a_blip_in_a_new_conversation_does_not_put_the_old_one_back_on_screen(
    app: AppHarness, server: _Server
) -> None:
    """The point: what I am looking at is the conversation I started.

    The same defect from the end the owner lives at: a blank conversation that
    comes back holding messages nobody in it has said. It is also the half that
    makes the request matter — yesterday's words appearing under today's is the
    app losing my place, and it is what the owner would photograph.
    """
    server.answer_offers(app)
    _i_start_a_new_conversation(app, server)
    assert app.page.locator(".msg").count() == 0, (
        "the new conversation did not start blank"
    )

    _the_connection_drops_and_is_rebuilt(app, server)

    assert app.page.locator(".msg").count() == 0, (
        "my new conversation came back with last night's messages in it"
    )


def test_a_blip_while_i_am_in_a_conversation_comes_back_to_that_conversation(
    app: AppHarness, server: _Server
) -> None:
    """The inverse: a reconnect must never start a conversation of its own.

    Answering every blip with "new conversation" would pass both tests above
    and be the worse bug: the owner loses their place mid-sentence, and what
    they said before it is filed somewhere they will not think to look.
    """
    server.answer_offers(app)
    _i_come_back_to_last_night(app, server)

    _the_connection_drops_and_is_rebuilt(app, server)

    assert len(server.asked) == 2, "the connection did not drop and come back once"
    assert f"session={LAST_NIGHT}" in server.asked[-1], (
        "the connection blipped and took my conversation with it"
    )
    assert [message for message in app.page.locator(".msg").all_text_contents()], (
        "the conversation I was in came back empty"
    )


def test_a_blip_during_my_first_message_resumes_the_conversation_it_is_in(
    app: AppHarness, server: _Server
) -> None:
    """Defect A (e2e `test_a_message_i_am_still_speaking_survives_a_reconnect`): a
    new conversation has its name from the channel but no stored row until a turn
    lands. The reconnect's offer resumes it with no turns, and its transcript is not
    found (`session_detail` reads only the store), which is that conversation's
    whole transcript, not a failed reconnect.

    Reddening value: the retry's peer never given the server's answer, the attempt
    failed at `offer_request` (e2e: "the replacement peer never resumed the same
    session"; field: "Connection failed").
    """
    server.keep_unstored_conversations_open()
    server.answer_offers(app)
    _i_start_a_new_conversation(app, server)
    app.break_endpoint("/api/sessions/fresh-1", 404)
    before = cast(int, app.page.evaluate("() => window.__rtc.peers.length"))

    app.drive("failed")
    app.page.wait_for_function(
        "() => window.Reconnect.recovering === true", timeout=1000
    )
    delay_ms = cast(float, app.page.evaluate("() => window.Reconnect.DELAYS_MS[0]"))
    app.fast_forward(delay_ms / 1000)
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count", arg=before, timeout=8000
    )
    app.page.wait_for_function("() => connectionAttempt === null", timeout=8000)

    assert "session=fresh-1" in server.asked[-1], (
        f"the retry did not ask for the conversation I was in: {server.asked[-1]}"
    )
    answered = app.page.evaluate(
        "() => window.__rtc.peers.at(-1).remoteDescription !== null"
    )
    state = app.page.evaluate("() => document.getElementById('status').dataset.state")
    assert answered, (
        f"the reconnect to my new conversation failed after the server answered it: {state}"
    )


def test_a_lost_transcript_of_a_conversation_with_turns_still_fails_the_reconnect(
    app: AppHarness, server: _Server
) -> None:
    """The guard above is for a conversation with nothing stored yet. When the offer
    resumes it with turns, a transcript that is not found is lost history, and the
    reconnect must not carry on as if the offer's turns were all of it.

    Reddening value: the retry's peer given the server's answer.
    """
    server.keep_unstored_conversations_open()
    server.answer_offers(app)
    _i_start_a_new_conversation(app, server)
    server.stored["fresh-1"] = LAST_NIGHT_TURNS
    app.break_endpoint("/api/sessions/fresh-1", 404)
    before = cast(int, app.page.evaluate("() => window.__rtc.peers.length"))

    app.drive("failed")
    app.page.wait_for_function(
        "() => window.Reconnect.recovering === true", timeout=1000
    )
    delay_ms = cast(float, app.page.evaluate("() => window.Reconnect.DELAYS_MS[0]"))
    app.fast_forward(delay_ms / 1000)
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count", arg=before, timeout=8000
    )
    app.page.wait_for_function("() => connectionAttempt === null", timeout=8000)

    assert "session=fresh-1" in server.asked[-1], (
        f"the retry did not ask for the conversation I was in: {server.asked[-1]}"
    )
    answered = app.page.evaluate(
        "() => window.__rtc.peers.at(-1).remoteDescription !== null"
    )
    assert not answered, (
        "the reconnect went on without the stored transcript of a conversation "
        "the server said has turns"
    )
