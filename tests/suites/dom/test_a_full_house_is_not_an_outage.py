"""Every conversation place is taken, and I am one too many.

Measured 2026-12-23 with every place held: the person past the last one read that the
message could not be answered two seconds before the answer came, then that the app was
"trying to get back", and the page never took the place that came free. The server was
there all along and answers what is posted to it, so nothing here is a failure to tell.
"""

from __future__ import annotations

import json
from typing import cast
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import LANE_CAPTURE_KIND, AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_IN_THE_CAPTURE_CONTEXT,
    RATE,
    ramp_span,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_voice_turn_terminal_disposition import (
    _capture_turn,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.voice_capture_observer import (
    observe_native_capture,
    wait_for_capture_progress,
)

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]

_NOW = """() => {
    const shown = element => element && !element.closest("[hidden]") && element.checkVisibility();
    return {
        banner: shown(document.getElementById("network-banner")),
        buttons: [...document.querySelectorAll("#chat .msg button, #network-banner button")].filter(shown).length,
        status: document.getElementById("status").textContent,
        starting: I18n.t("serverStarting"),
        failed: I18n.t("connectionFailed"),
    };
}"""


_CONNECT = "() => { void startConversation().catch(observeConnectionRejection); }"
_NEW = "() => document.dispatchEvent(new CustomEvent('therapy:session-new'))"


class _House:
    """The server's door: closed, and what was asked at it."""

    def __init__(self) -> None:
        self.has_a_place = False
        self.refused: list[str] = []


def _refuse_every_offer(app: AppHarness, detail: dict[str, object], start: str = _CONNECT) -> _House:
    """The server answers each offer as it does while it can seat nobody."""
    house = _House()

    def answer(route: Route) -> None:
        if house.has_a_place:
            route.fallback()
            return
        house.refused.append(route.request.url)
        route.fulfill(
            status=503, headers={"Retry-After": "1"}, content_type="application/json",
            body=json.dumps({"detail": {"reason": "warming", "message": "", **detail}}),
        )

    app.page.route("**/api/offer*", answer)
    app.page.evaluate(start)
    app.page.wait_for_function("() => connectionAttempt?.stage === 'offer_request'")
    return house


def test_a_full_house_is_never_told_and_the_place_that_comes_free_is_taken(app: AppHarness) -> None:
    """Window: ten minutes without a place, then one. Mutation: count a full house among the
    failed tries -> RED, the outage banner after four minutes."""
    house = _refuse_every_offer(app, {"full": True})

    for _ in range(60):
        app.let_attempts_run(10)
        now = cast("dict[str, object]", app.page.evaluate(_NOW))
        assert (now["banner"], now["buttons"]) == (False, 0), now
        assert now["status"] not in (now["starting"], now["failed"]), now
    assert len(house.refused) >= 100, "the app stopped asking for a place"

    house.has_a_place = True
    peers = app.page.evaluate("() => window.__rtc.peers.length")
    app.let_attempts_run(5)
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    assert app.transport == "connected", f"{peers} peers before the place came free"


def test_the_place_that_comes_free_is_taken_in_the_conversation_my_message_opened(app: AppHarness) -> None:
    """I speak while no place is free: my message is posted and opens a conversation. The offer
    that was already waiting still asked for a new one, so what I said next went into another
    conversation, above the reply on the screen.

    Mutation: ask for the place as the wait began -> RED, an offer that names no conversation.
    """
    posted: list[str] = []

    def accept(route: Route) -> None:
        posted.append(urlsplit(route.request.url).path.split("/")[3])
        route.fulfill(status=202, content_type="application/json", body='{"status": "accepted"}')

    app.page.route("**/api/sessions/*/voice-turns/*", accept)
    house = _refuse_every_offer(app, {"full": True}, _NEW)
    assert "new_session" in parse_qs(urlsplit(house.refused[0]).query)
    observe_native_capture(app)
    app.page.evaluate("() => document.dispatchEvent(new CustomEvent('therapy:voice-start', {detail: {mode: 'tap'}}))")
    wait_for_capture_progress(app, nonzero=True)
    app.page.wait_for_timeout(400)
    app.page.evaluate("() => document.dispatchEvent(new CustomEvent('therapy:voice-end', {detail: {cancelled: false}}))")
    for _ in range(75):
        app.let_attempts_run(1)
        app.page.wait_for_timeout(200)
        if posted:
            break
    assert len(posted) == 1, posted

    app.let_attempts_run(8)

    assert app.page.evaluate("() => openSessionId") == posted[0]
    asked = parse_qs(urlsplit(house.refused[-1]).query)
    assert (asked.get("session"), asked.get("new_session")) == ([posted[0]], None), house.refused[-1]


def test_a_server_that_never_finishes_starting_is_told_all_the_same(app: AppHarness) -> None:
    """The same refusal without a full house: nobody is there to answer what I say.
    Mutation: excuse every refused offer -> RED, never told."""
    _refuse_every_offer(app, {})
    app.let_attempts_run(120)
    assert not app.banner_visible

    app.exhaust_recovery()

    assert app.banner_visible


def _capture_spoken_turn(app: AppHarness) -> str:
    if LANE_CAPTURE_KIND == "worklet":
        # Keep the sample-exact stimulus in the worklet's own clock, without device resampling.
        simulate_default_audio_rate(app, RATE)
        app.page.add_init_script(RAMP_IN_THE_CAPTURE_CONTEXT)
        app.reopen()
    turn_id = _capture_turn(app, session_id="session-durable")
    # _capture_turn holds for 400 ms after the first sound. Check that much and continuity to the end.
    first, last, unbroken = ramp_span(wire_turns(app)[turn_id])
    assert first == 1, (first, last)
    assert last >= RATE * 400 // 1_000, (first, last)
    assert unbroken, (first, last)
    return turn_id


@pytest.mark.realtime_audio
@pytest.mark.usefixtures("speaking_microphone")
@pytest.mark.parametrize("words_first", [True, False], ids=["words-first", "together"])
def test_a_reply_that_lands_while_i_have_no_place_is_shown(app: AppHarness, words_first: bool) -> None:
    """No channel brings it, so the page has to ask. The server recognises my message, and only
    then writes the reply: the page's look in between must not be its last.

    Mutation: stop asking once the words are here -> RED, a message that is never answered.
    """
    turn_id = _capture_spoken_turn(app)
    app.page.evaluate("""(turn) => {
        window.__reads = 0;
        window.__server = {words: false, reply: false};
        api = async () => {
            window.__reads += 1;
            const {words, reply} = window.__server;
            const base = {session_id: "session-durable", modality: "voice", has_audio: true, language: "en"};
            return {
                turns: [
                    ...(words ? [{...base, id: 71, role: "user", client_turn_id: turn, text: "I had a long day."}] : []),
                    ...(reply ? [{...base, id: 72, role: "assistant", audio_url: "/api/turns/72/audio",
                        text: "Tell me about it."}] : []),
                ],
                voice_intakes: [{turn_id: turn, session_id: "session-durable", ordinal: 1,
                    revision: reply ? 3 : words ? 2 : 1, status: reply ? "completed" : "processing",
                    assistant_turn_id: reply ? 72 : null}],
            };
        };
    }""", turn_id)
    app.receive({
        "type": "audio_turn_ack", "turn_id": turn_id, "session_id": "session-durable",
        "status": "accepted", "acceptance": "durable_audio",
    })
    app.page.evaluate("() => channel.close()")
    _refuse_every_offer(app, {"full": True})
    app.let_attempts_run(40)

    if words_first:
        app.page.evaluate("() => { window.__server.words = true; }")
        app.let_attempts_run(10)
        assert app.page.locator("#chat .msg.user", has_text="I had a long day.").count() == 1
    app.page.evaluate("() => { window.__server = {words: true, reply: true}; }")
    app.let_attempts_run(20)

    assert app.page.locator("#chat .msg.assistant", has_text="Tell me about it.").count() == 1
    assert app.page.locator("#chat .msg.user .voice-status-dots").count() == 0
    asked = app.page.evaluate("() => window.__reads")
    app.let_attempts_run(30)
    assert app.page.evaluate("() => window.__reads") == asked, "still asking after the answer"


@pytest.mark.realtime_audio
@pytest.mark.usefixtures("speaking_microphone")
@pytest.mark.parametrize("older", ["voice", "text"])
@pytest.mark.parametrize("server", ["lists-it", "does-not-list-it-yet", "has-its-words"])
def test_my_waiting_message_stays_below_the_older_ones_when_i_come_back_to_it(
    app: AppHarness, server: str, older: str,
) -> None:
    """I speak, look at another conversation and return while the message is worked on. The older
    messages were drawn after it, so it stood above them until its words came; a typed one
    pushed it up again, because it has no place in the server's list of recordings.

    Mutations: leave it where it was drawn before the older ones -> RED; take a stored message
    without a place for a later one -> RED with older typed messages.
    """
    turn_id = _capture_spoken_turn(app)
    app.page.evaluate("""([turn, server, older]) => {
        const row = {session_id: "session-durable", modality: "voice", language: "en"};
        const intake = {session_id: "session-durable", revision: 1};
        const listed = [
            ...(older === "voice" ? [{...intake, turn_id: "older", ordinal: 1, status: "completed",
                assistant_turn_id: 52}] : []),
            ...(server === "does-not-list-it-yet" ? []
                : [{...intake, turn_id: turn, ordinal: 2, status: "processing"}]),
        ];
        api = async (path) => path.includes("another") ? {turns: [], voice_intakes: []} : {
            turns: [
                {...row, id: 51, role: "user", modality: older, client_turn_id: "older", text: "Yesterday was long."},
                {...row, id: 52, role: "assistant", modality: older, text: "It sounds like it."},
                ...(server === "has-its-words" ? [{...row, id: 53, role: "user", client_turn_id: turn,
                    has_audio: true, text: "Today was longer."}] : []),
            ],
            voice_intakes: listed,
        };
    }""", [turn_id, server, older])
    app.receive({
        "type": "audio_turn_ack", "turn_id": turn_id, "session_id": "session-durable",
        "status": "accepted", "acceptance": "durable_audio",
    })
    _refuse_every_offer(app, {"full": True}, "() => channel.close()")
    rows = """() => [...document.querySelectorAll('#chat > .msg')].map(row => row.dataset.turnId ?? 'waiting')"""
    seen: list[list[str]] = []
    for session in ("another", "session-durable"):
        app.page.evaluate(
            "id => document.dispatchEvent(new CustomEvent('therapy:session-open', {detail: {sessionId: id}}))", session,
        )
        app.page.wait_for_function("id => openSessionId === id", arg=session)
        for _ in range(6):
            app.let_attempts_run(1)
            seen.append(app.page.evaluate(rows))
    assert seen[-1] == ["51", "52", "53" if server == "has-its-words" else "waiting"], seen
    assert not [row for row in seen if "51" in row and row != seen[-1]], seen
