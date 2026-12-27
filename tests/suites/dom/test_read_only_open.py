"""Reading a conversation should not be the same act as having one.

Two ways in, both wrong in the same direction. Tapping a past conversation
connected — microphone, peer, the whole session lifecycle — for someone who may
only want to re-read something. And coming back to the app with a live session
showed an empty shell, because auto-resume was gated on a `sessionStorage` flag
that a genuine reopen has already cleared: the one case the gate existed for was
the one where it never fired.

The fix for both is the same. Opening is reading: the transcript renders from
history, with no peer connection, no microphone prompt and no presence change.
Connecting is what happens when the owner says something, and that is the only
thing that should cost a session.

These pin that contract now that it exists.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from playwright.sync_api import Locator

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

Arrival = Callable[[AppHarness], None]

SESSION = "sess-1"
TITLE = "Sleep"
# The server's own shape, field for field — see `session_detail` and
# `_client_turns` in `server/app.py`. A convenient fake here would let the fix
# pass these while failing against the endpoint it actually reads.
DETAIL: dict[str, object] = {
    "session": {
        "id": SESSION,
        "started_at": "2026-07-19T21:00:00+00:00",
        "ended_at": None,
        "summary": None,
        "title": TITLE,
        "recap": None,
        "title_source": "auto",
    },
    "turns": [
        {
            "id": 1,
            "session_id": SESSION,
            "ts": "2026-07-19T21:00:01+00:00",
            "role": "user",
            "modality": "voice",
            "language": "en",
            "text": "I slept badly",
            "has_audio": False,
            "peaks": None,
        },
        {
            "id": 2,
            "session_id": SESSION,
            "ts": "2026-07-19T21:00:09+00:00",
            "role": "assistant",
            "modality": "text",
            "language": "en",
            "text": "Tell me about it",
            "has_audio": False,
            "peaks": None,
        },
    ],
}
TURNS = cast("list[dict[str, object]]", DETAIL["turns"])
SPOKEN = [str(turn["text"]) for turn in TURNS]


def _server_has_the_session(app: AppHarness) -> None:
    """A live resumable session, as the server reports it to anyone asking.

    Every endpoint, not just the one the fix will read. The offer answer
    already carries the resumed transcript — that is how connecting shows one
    today — so a fake that omitted it would make opening-by-connecting fail
    here for a reason the real server does not have, and the guards below would
    stop meaning what they say.
    """
    app.api["/api/resumable"] = {"session_id": SESSION}
    app.api[f"/api/sessions/{SESSION}"] = DETAIL
    app.api["/api/sessions"] = {"sessions": [DETAIL["session"]]}
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "session_id": SESSION,
        "resumed": True,
        "turns": [
            {key: turn[key] for key in ("role", "text", "language", "modality")}
            for turn in TURNS
        ],
    }


def _reopened(app: AppHarness) -> None:
    """The F15 way in: come back to the app and find the session still open."""
    _server_has_the_session(app)
    app.reopen()


def _opened_from_history(app: AppHarness) -> None:
    """The §8.8 way in: tap the conversation in the history sheet."""
    _server_has_the_session(app)
    app.page.evaluate(
        """(sessionId) => document.dispatchEvent(
            new CustomEvent("therapy:session-open", { detail: { sessionId } }),
        )""",
        SESSION,
    )


def _wait_for_transcript(app: AppHarness) -> None:
    """Wait for the conversation to appear, but not for the default 30 s.

    Rendering it is a routed fetch and a loop over two turns. A red here means
    it never renders at all, and the file should say so in seconds.
    """
    app.page.wait_for_function(
        "(text) => document.getElementById('chat').textContent.includes(text)",
        arg=SPOKEN[0],
        timeout=8000,
    )


def _wait_for_the_offer_to_be_answered(app: AppHarness) -> None:
    """Wait past the peer to the answer, which is where a resume happens.

    A peer exists before the offer is even posted, so waiting for one leaves the
    interesting half of the round trip still in flight: the query string that
    names the conversation, and the transcript that comes back with it.
    """
    app.page.wait_for_function("() => peerConnectionId !== null", timeout=8000)


def _transcript(app: AppHarness) -> str:
    return app.page.evaluate("() => document.getElementById('chat').textContent")


def _say(app: AppHarness, text: str) -> None:
    """Type a message the way the owner does: open the field, type, send."""
    assert not app.page.evaluate(
        "() => document.getElementById('controls').hidden",
    ), "there was no composer to say anything into"
    app.page.click("#text-toggle")
    app.page.fill("#text", text)
    app.page.press("#text", "Enter")


@pytest.mark.parametrize(
    "arrive",
    [_reopened, _opened_from_history],
    ids=["reopened", "from-history"],
)
def test_arriving_at_a_conversation_shows_what_was_said(
    app: AppHarness,
    arrive: Arrival,
) -> None:
    """A pin for both ways in, which failed for two different reasons.

    Reopening rendered an empty shell while the transcript sat on the server.
    Opening from history did show it — by connecting first, which is the other
    half of the defect and is pinned separately below.
    """
    arrive(app)

    _wait_for_transcript(app)
    transcript = _transcript(app)
    for said in SPOKEN:
        assert said in transcript, "the open conversation was not shown"


@pytest.mark.parametrize(
    "arrive",
    [_reopened, _opened_from_history],
    ids=["reopened", "from-history"],
)
def test_reading_a_conversation_costs_no_connection(
    app: AppHarness,
    arrive: Arrival,
) -> None:
    """Re-reading something should not spend a session on it.

    This is also what makes §8.5's "what's stored" counts stable while
    browsing: a read that connects writes a session row for a read.

    Both ways in are pinned here. `from-history` is the one that connected;
    `reopened` did nothing at all, and is here to stop the fix for that from
    arriving as a connection, which is the shape the other half already had.
    """
    arrive(app)

    assert app.page.evaluate("() => window.__rtc.peers.length") == 0, (
        "reading a transcript opened a peer connection"
    )
    assert app.transport in ("idle", "offline"), "reading moved the transport"


def test_opening_history_from_a_live_conversation_stops_then_reads(
    app: AppHarness,
) -> None:
    """A history read replaces a live peer without opening another one."""
    app.page.evaluate("() => { resumableSessionId = 'a-different-open-session'; }")
    app.api["/api/voice/disconnect"] = {}
    app.start_conversation()
    app.page.wait_for_function("() => peerConnectionId !== null", timeout=8000)

    _opened_from_history(app)
    _wait_for_transcript(app)

    assert app.page.evaluate("() => peerConnectionId") is None, (
        "opening stored history left the previous conversation connected"
    )
    assert app.page.evaluate("() => window.__rtc.peers.length") == 1, (
        "reading stored history opened a replacement peer"
    )
    assert app.page.evaluate("() => resumableSessionId") is None, (
        "the stored transcript retained a different resumable conversation"
    )
    app.page.click("#more")
    app.page.wait_for_selector(".sheet.show", timeout=4000)
    assert app.page.locator(".sheet.show button.opt[data-id='end']").count() == 0, (
        "the stored transcript offered to end a different conversation"
    )


@pytest.mark.parametrize(
    "arrive",
    [_reopened, _opened_from_history],
    ids=["reopened", "from-history"],
)
def test_reading_a_conversation_never_asks_for_the_microphone(
    app: AppHarness,
    arrive: Arrival,
) -> None:
    """The permission prompt is the part that cannot be taken back.

    A connection can be closed; a prompt the owner did not expect is a
    permanent change in how much they trust the app to be idle.
    """
    arrive(app)

    assert app.microphone_requests == 0


def test_the_conversation_on_screen_is_named(app: AppHarness) -> None:
    """F15 asks for it *titled*, not just present.

    An untitled wall of turns does not tell someone which conversation they
    came back to, which is most of what reopening is for.
    """
    _reopened(app)

    _wait_for_transcript(app)
    assert TITLE in app.page.evaluate(
        "() => document.getElementById('session-title')?.textContent ?? ''",
    )


def test_the_conversation_opens_where_it_was_left(app: AppHarness) -> None:
    """F15 asks for it *scrolled* too, and a long one is the only test of that.

    Two turns fit on any screen, so a short transcript would pass this however
    it rendered. Coming back to the top of a month-old conversation means
    scrolling past all of it to reach the part you came back for.
    """
    _server_has_the_session(app)
    long_detail = dict(DETAIL)
    long_detail["turns"] = [
        {**dict(TURNS[index % 2]), "id": index, "text": f"turn number {index}"}
        for index in range(60)
    ]
    app.api[f"/api/sessions/{SESSION}"] = long_detail
    app.reopen()

    app.page.wait_for_function(
        "() => document.getElementById('chat').textContent.includes('turn number 59')",
        timeout=8000,
    )
    assert (
        app.page.evaluate(
            """() => {
            const chat = document.getElementById("chat");
            return chat.scrollHeight - chat.clientHeight - chat.scrollTop;
        }""",
        )
        < 4
    ), "the transcript opened at the top of the conversation"


def test_saying_something_is_what_starts_the_conversation(app: AppHarness) -> None:
    """The inverse, and the whole point: intent activates, reading does not.

    A read-only transcript that could never be resumed would have replaced one
    broken behaviour with another. Sending connects, and resumes the session
    already on screen rather than opening a second one.
    """
    _reopened(app)
    assert app.page.evaluate("() => window.__rtc.peers.length") == 0

    _say(app, "still here")

    app.page.wait_for_function("() => window.__rtc.peers.length === 1")
    assert app.page.evaluate("() => resumableSessionId") == SESSION, (
        "sending opened a new conversation instead of resuming the one shown"
    )


def test_speaking_resumes_the_conversation_being_read(app: AppHarness) -> None:
    """Which conversation gets activated is the one on screen, not the recent one.

    Opening an old conversation from history and then saying something has to
    continue *that* one. Falling through to whatever is resumable would put the
    owner's reply into a different conversation than the one they were reading,
    which is the version of this mistake nobody notices until later.
    """
    _server_has_the_session(app)
    app.api["/api/resumable"] = {"session_id": "sess-today"}
    _opened_from_history(app)
    _wait_for_transcript(app)

    _say(app, "still here")
    _wait_for_the_offer_to_be_answered(app)

    assert f"session={SESSION}" in app.offers[-1], (
        f"connected to something other than the conversation on screen: {app.offers}"
    )


@pytest.mark.parametrize(
    "arrive",
    [_reopened, _opened_from_history],
    ids=["reopened", "from-history"],
)
def test_reading_a_conversation_collapses_the_welcome_portrait(
    app: AppHarness,
    arrive: Arrival,
) -> None:
    """A pin: reading a conversation collapses the portrait so the transcript has room.

    The portrait welcomes an empty home screen; it has no business taking the
    top third of the display when there are words below it to read. It collapses
    for a live call, and a read is a conversation on screen too — which is the
    case that was left out, so opening one to re-read it buries what it opened.
    """
    arrive(app)
    _wait_for_transcript(app)

    assert app.page.evaluate(
        "() => document.documentElement.classList.contains('conversation-active')",
    ), "reading a conversation left the welcome portrait standing over it"
    # The symptom the owner actually sees, not just the class that should cause
    # it: the portrait has to give the transcript the room.
    app.page.wait_for_function(
        "() => document.querySelector('.companion-portrait').getBoundingClientRect().height < 8",
        timeout=4000,
    )
    app.screenshot(f"read-portrait-{arrive.__name__.strip('_').replace('_', '-')}")


def test_a_live_conversation_collapses_the_portrait_only_once_it_has_content(app: AppHarness) -> None:
    """Connecting an empty live call keeps the welcome portrait visible; once a turn lands it collapses."""
    assert not app.page.evaluate(
        "() => document.documentElement.classList.contains('conversation-active')",
    ), "the home screen collapsed its own portrait before anything opened"

    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function("() => peerConnectionId !== null", timeout=8000)

    assert app.page.evaluate(
        "() => document.documentElement.classList.contains('conversation-active')",
    ), "connecting to a conversation did not mark conversation-active"
    # Empty #chat must never collapse into a blank black screen.
    assert app.page.evaluate(
        "() => document.querySelector('.companion-portrait').getBoundingClientRect().height",
    ) > 40, "an empty live conversation collapsed the welcome portrait into a blank screen"

    # Once a message lands in #chat, the portrait collapses to give the transcript room.
    app.receive({"type": "transcript", "role": "user", "text": "Hello"})
    app.page.wait_for_function(
        "() => document.querySelector('.companion-portrait').getBoundingClientRect().height < 8",
        timeout=4000,
    )


def test_the_home_screen_keeps_its_welcome_portrait(app: AppHarness) -> None:
    """The inverse: with nothing to read, the portrait is the whole point.

    Collapsing it unconditionally would trade one emptiness for another — a home
    screen that is all dock and no companion.
    """
    assert not app.page.evaluate(
        "() => document.documentElement.classList.contains('conversation-active')",
    ), "the home screen marked itself as an active conversation"
    assert (
        app.page.evaluate(
            "() => document.querySelector('.companion-portrait').getBoundingClientRect().height",
        )
        > 40
    ), "the welcome portrait was collapsed with nothing on screen to read"


def test_the_read_only_transcript_survives_being_activated(app: AppHarness) -> None:
    """The other inverse: connecting must not wipe what it was resuming.

    History renders once per connection, and the read arrives before the
    connection does. A second render that clears first would blank the
    transcript the owner was just reading; a second render that appends would
    show every turn twice.
    """
    _reopened(app)
    _wait_for_transcript(app)

    _say(app, "still here")
    _wait_for_the_offer_to_be_answered(app)

    transcript = _transcript(app)
    for said in SPOKEN:
        assert transcript.count(said) == 1, "resuming re-rendered the transcript"


# The third way in, and the one the owner meets most: opening the app cold. The
# launch rule (§5.6 / gate 6) is narrow and load-bearing — return to the
# conversation still *open*, and *never* auto-open a finalized one. The resume
# window belongs to the server: an unfinalized session that has aged out of it is
# no longer "resumable", yet it is still where the owner was, so arrival reads it
# (no peer, no mic) rather than blanking over it. When nothing is open, the empty
# home is the honest answer — a finalized transcript is not shown in its place.
#
# This file once asserted the opposite (a finalized session read onto arrival),
# which was the bug the owner hit within seconds: a finished one-line "Hi!" shown
# on top while nine still-open conversations sat in the list. Rewritten to the
# spec, both polarities, per §11a.

_ACTIVE_SUMMARY: dict[str, object] = {
    "id": SESSION,
    "started_at": "2026-07-19T21:00:00+00:00",
    "ended_at": None,  # still open — this is the one arrival returns to
    "summary": None,
    "title": TITLE,
    "recap": None,
    "title_source": "auto",
    "persona": "luna",
    "turn_count": len(TURNS),
    "preview": SPOKEN[-1],
    "pinned": False,
}

# A newer conversation the owner has since finished. Newest of all by the clock,
# but finalized — gate 6 forbids arrival landing on it, so it must be passed over
# for the open one beneath it (and, alone, must leave the home empty).
FINALIZED = "sess-finalized"
FINALIZED_WORDS = "all wrapped up now"
_FINALIZED_SUMMARY: dict[str, object] = {
    **_ACTIVE_SUMMARY,
    "id": FINALIZED,
    "title": "Later, and done",
    "started_at": "2026-07-20T09:00:00+00:00",  # newer than the open one
    "ended_at": "2026-07-20T09:30:00+00:00",
    "turn_count": 1,
    "preview": FINALIZED_WORDS,
}
_FINALIZED_DETAIL: dict[str, object] = {
    "session": {
        "id": FINALIZED,
        "started_at": "2026-07-20T09:00:00+00:00",
        "ended_at": "2026-07-20T09:30:00+00:00",
        "summary": None,
        "title": "Later, and done",
        "recap": None,
        "title_source": "auto",
    },
    "turns": [
        {
            "id": 9,
            "session_id": FINALIZED,
            "ts": "2026-07-20T09:00:01+00:00",
            "role": "user",
            "modality": "text",
            "language": "en",
            "text": FINALIZED_WORDS,
            "has_audio": False,
            "peaks": None,
        },
    ],
}


def _arrived_to_the_open_conversation(app: AppHarness) -> None:
    """Come back cold to a conversation still open: nothing the server calls
    resumable (it has aged out of the window), but it is unfinalized and has
    words in it, so arrival reads it back onto the screen."""
    app.api["/api/resumable"] = {"session_id": None}
    app.api["/api/sessions"] = {"sessions": [_ACTIVE_SUMMARY]}
    app.api[f"/api/sessions/{SESSION}"] = DETAIL
    app.reopen()


def test_arriving_returns_to_the_conversation_still_open(app: AppHarness) -> None:
    """Arriving cold with a conversation still open reads it onto the screen
    rather than a blank home (§5.6: an unfinalized session is where the owner
    was, even once it has aged out of the resume window)."""
    _arrived_to_the_open_conversation(app)

    _wait_for_transcript(app)
    transcript = _transcript(app)
    for said in SPOKEN:
        assert said in transcript, "arrived to a blank home, not the open conversation"
    app.screenshot("arrival-open-conversation")


def test_reading_the_open_conversation_on_arrival_costs_no_connection(
    app: AppHarness,
) -> None:
    """Returning to the open conversation on arrival is a read, not a resume — no
    peer, no microphone, no presence change — until the owner chooses to speak,
    exactly as tapping it in the list already does."""
    _arrived_to_the_open_conversation(app)
    _wait_for_transcript(app)

    assert app.page.evaluate("() => window.__rtc.peers.length") == 0, (
        "reading the open conversation opened a peer connection"
    )
    assert app.microphone_requests == 0, (
        "reading the open conversation asked for the microphone"
    )
    assert app.transport in ("idle", "offline"), (
        "reading the open conversation moved the transport"
    )


def test_arrival_skips_a_newer_finalized_conversation_for_the_open_one(
    app: AppHarness,
) -> None:
    """A pin: arrival skips a newer finalized session for the conversation still
    open beneath it, never landing on it just because it has the newest turn.

    §5.6 / gate 6: a finalized session is *never* auto-opened. With a finished
    one-liner newest of all — the owner's real "Hi!" — arrival must skip it for
    the conversation still open, not read the dead one onto the screen.
    """
    app.api["/api/resumable"] = {"session_id": None}
    app.api["/api/sessions"] = {"sessions": [_FINALIZED_SUMMARY, _ACTIVE_SUMMARY]}
    app.api[f"/api/sessions/{SESSION}"] = DETAIL
    app.api[f"/api/sessions/{FINALIZED}"] = _FINALIZED_DETAIL
    app.reopen()

    # Either code path sets an open session; the bug sets the *wrong* one.
    app.page.wait_for_function("() => openSessionId !== null", timeout=8000)
    assert app.page.evaluate("() => openSessionId") == SESSION, (
        "arrival opened the newer finalized conversation, not the one still open"
    )
    assert FINALIZED_WORDS not in _transcript(app), (
        "arrival read the finalized conversation's words onto the screen"
    )
    app.screenshot("arrival-skips-newer-finalized")


def test_arriving_with_only_finalized_conversations_shows_the_empty_home(
    app: AppHarness,
) -> None:
    """A pin: with nothing open, a finalized last conversation is not read onto
    arrival — gate 6 forbids it. §5.6 is explicit: otherwise, the empty home.

    A finalized-only inbox must leave the home empty: no open session, no
    transcript, the welcome portrait still up — never a finalized read.
    """
    app.api["/api/resumable"] = {"session_id": None}
    app.api["/api/sessions"] = {"sessions": [_FINALIZED_SUMMARY]}
    app.api[f"/api/sessions/{FINALIZED}"] = _FINALIZED_DETAIL
    app.reopen()

    # Give auto-resume the room it needs to (wrongly) read the finalized one.
    app.page.wait_for_timeout(1500)
    assert app.page.evaluate("() => openSessionId") is None, (
        "arrival opened a finalized conversation instead of the empty home"
    )
    assert FINALIZED_WORDS not in _transcript(app), (
        "arrival read a finalized conversation onto the home screen"
    )
    assert not app.page.evaluate(
        "() => document.documentElement.classList.contains('conversation-active')"
    ), "a finalized-only arrival collapsed the welcome home into a conversation"
    app.screenshot("arrival-finalized-only-empty-home")


def test_arriving_skips_an_empty_session_for_the_open_one(
    app: AppHarness,
) -> None:
    """A connect that dropped before a word leaves an empty session — still open,
    but with nothing in it, and newest of all. Arrival skips past the empty shell
    to the conversation still open that actually has words in it."""
    empty = {
        **_ACTIVE_SUMMARY,
        "id": "sess-empty",
        "turn_count": 0,
        "preview": "",
        "started_at": "2026-07-20T09:00:00+00:00",  # newer than SESSION, still open
    }
    app.api["/api/resumable"] = {"session_id": None}
    app.api["/api/sessions"] = {"sessions": [empty, _ACTIVE_SUMMARY]}
    app.api[f"/api/sessions/{SESSION}"] = DETAIL
    app.reopen()

    _wait_for_transcript(app)
    assert app.page.evaluate("() => openSessionId") == SESSION, (
        "arrival opened the empty session instead of the open conversation"
    )


INTAKE_ONLY_SESSION = "sess-intake-only"
INTAKE_TURN = "accepted-voice-turn"
SERVER_ACCEPTED_AT = datetime(2026, 11, 3, 15, tzinfo=UTC)


def _arrive_to_processing_intake(
    app: AppHarness,
    *,
    voice_intake_count: int = 1,
    age_ms: int = 0,
    accepted_at: datetime | None = None,
    directly_resumable: bool = False,
) -> Locator:
    accepted = accepted_at or datetime.now(UTC)
    summary = {
        **_ACTIVE_SUMMARY,
        "id": INTAKE_ONLY_SESSION,
        "turn_count": 0,
        "voice_intake_count": voice_intake_count,
        "preview": "",
    }
    detail: dict[str, object] = {
        "session": {
            **cast("dict[str, object]", DETAIL["session"]),
            "id": INTAKE_ONLY_SESSION,
        },
        "turns": [],
        "voice_intakes": [
            {
                "turn_id": INTAKE_TURN,
                "session_id": INTAKE_ONLY_SESSION,
                "ordinal": 1,
                "status": "processing",
                "outcome": None,
                "revision": 1,
                "accepted_at": accepted.isoformat(),
                "age_ms": age_ms,
            }
        ],
    }
    app.api["/api/resumable"] = {
        "session_id": INTAKE_ONLY_SESSION if directly_resumable else None
    }
    app.api["/api/sessions"] = {"sessions": [summary]}
    app.api[f"/api/sessions/{INTAKE_ONLY_SESSION}"] = detail
    app.reopen()
    return app.page.locator(f".msg.user[data-client-turn-id='{INTAKE_TURN}']")


def test_arriving_returns_to_an_accepted_untranscribed_voice_turn(
    app: AppHarness,
) -> None:
    pending = _arrive_to_processing_intake(app)

    pending.wait_for()
    assert app.page.evaluate("() => openSessionId") == INTAKE_ONLY_SESSION
    assert pending.get_attribute("data-voice-pending") == "true"
    assert pending.get_attribute("data-voice-transcribing") == "true"


@pytest.mark.fake_clock
def test_a_page_clock_that_is_behind_does_not_move_when_i_am_told(
    app: AppHarness,
) -> None:
    app.page.clock.set_system_time(SERVER_ACCEPTED_AT - timedelta(minutes=5))
    bubble = _arrive_to_processing_intake(
        app,
        age_ms=140_000,
        accepted_at=SERVER_ACCEPTED_AT,
        directly_resumable=True,
    )
    bubble.wait_for()
    app.break_endpoint(f"/api/sessions/{INTAKE_ONLY_SESSION}")

    # Nobody answers for it any more: told a whole patience after the server last did,
    # whatever the page's clock says.
    assert app.let_the_tries_run_out(within=250) >= 195

    assert bubble.get_attribute("data-voice-retryable") == "true"
    assert bubble.get_attribute("data-voice-pending") is None


@pytest.mark.fake_clock
def test_the_servers_age_keeps_a_page_clock_that_is_ahead_from_telling_early(
    app: AppHarness,
) -> None:
    app.page.clock.set_system_time(SERVER_ACCEPTED_AT + timedelta(minutes=5))
    bubble = _arrive_to_processing_intake(
        app,
        age_ms=5_000,
        accepted_at=SERVER_ACCEPTED_AT,
        directly_resumable=True,
    )
    bubble.wait_for()

    app.fast_forward(10)

    assert bubble.get_attribute("data-voice-pending") == "true"
    assert bubble.get_attribute("data-voice-retryable") is None


def test_the_persona_picker_is_put_away_while_reading_on_arrival(
    app: AppHarness,
) -> None:
    """The conversation surfaced on arrival already has its persona.

    Its turns were spoken by one persona and its next ones will be too, so the
    picker is put away while it is on screen; New conversation is where the
    next pick is made.
    """
    assert app.page.locator("#avatar-pick").is_enabled(), (
        "the picker was withheld before anything opened"
    )

    _arrived_to_the_open_conversation(app)
    _wait_for_transcript(app)

    assert app.page.locator("#avatar-pick").is_disabled(), (
        "reading a conversation that holds turns left the persona picker offered"
    )
    app.screenshot("arrival-persona-picker-put-away")
