"""An error text is shown when there is nothing else the app can do, and at no moment before.

The owner, 2026-12-23: "That error message should be shown only when there's nothing else we
can do, when we give up". It used to come after 8 failed tries and 150 s, whatever was left.

Giving up (`Reconnect.gaveUp`): a try that began once the server had the time for one whole
repair of itself has failed too, to its own end, and it used every way there is. Telling is
not stopping: the tries go on, and the text leaves by itself once one works.
"""

from __future__ import annotations

import pytest

from scripts import watchdog
from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_a_fault_the_app_can_repair_is_not_told import (
    _SERVER_GIVES_UP,  # pyright: ignore[reportPrivateUsage]
    _a_question_the_server_could_not_answer,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_voice_turn_terminal_disposition import (
    _audio_turns,  # pyright: ignore[reportPrivateUsage]
    _capture_turn,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]

_TOLD = "#chat [data-voice-retryable] button, #chat [data-voice-undelivered-retry]"
_CLOCK = "() => Date.now()"


def _repair_s(app: AppHarness) -> int:
    return int(app.page.evaluate("() => Reconnect.SERVER_REPAIR_MS")) // 1000


def _peers(app: AppHarness) -> int:
    return int(app.page.evaluate("() => window.__rtc.peers.length"))


def _connected(app: AppHarness) -> None:
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")


def _live(app: AppHarness) -> None:
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def test_the_server_is_given_one_whole_repair_of_its_own(app: AppHarness) -> None:
    """Its watchdog notices a server that hangs after so many checks, stops it, and gives the new
    one its time to start. Slower checks there and the same patience here -> RED."""
    noticed = watchdog.DEFAULT_FAILURES * (watchdog.DEFAULT_INTERVAL + watchdog.DEFAULT_TIMEOUT)
    assert _repair_s(app) == noticed + watchdog.STOP_TIMEOUT + watchdog.DEFAULT_GRACE


def test_an_attempt_begun_too_soon_is_not_the_last_one(app: AppHarness) -> None:
    """It ends after the server had its time and began before: one more attempt is owed.
    Mutation: judge by when the attempt failed -> RED, told while a way was left."""
    _live(app)
    app.break_endpoint("/api/offer")
    app.drive("failed")
    dropped = app.page.evaluate(_CLOCK)

    def failing_for() -> float:
        return (app.page.evaluate(_CLOCK) - dropped) / 1000

    # Leave enough room for one max backoff pause (5 s) plus 1 s clock stepping
    # so the hanging attempt always begins before _repair_s and ends after it (STALL_MS = 15 s).
    while failing_for() < _repair_s(app) - 8:
        app.let_attempts_run(1)
        assert not app.banner_visible, f"told after {failing_for()} s"
    app.repair_endpoint("/api/offer")
    app.hang("/api/offer")
    slow = _peers(app)
    while _peers(app) == slow:
        app.let_attempts_run(1)
    assert failing_for() < _repair_s(app)
    while _peers(app) == slow + 1:
        app.let_attempts_run(1)
        assert not app.banner_visible, f"told after {failing_for()} s, by an attempt begun too soon"
    assert failing_for() > _repair_s(app), "the slow attempt ended before the case began"

    for _ in range(20):
        app.let_attempts_run(1)
        if app.banner_visible:
            break
    assert app.banner_visible, "the last attempt failed and nobody was told"


def test_the_server_that_says_it_is_starting_is_waited_for_to_the_end(app: AppHarness) -> None:
    """A server that answers "starting" is there: the offer it turns away waits inside its attempt.
    Mutation: count each "starting" as a failed try -> RED."""
    offers: list[str] = []

    def answer(route: object) -> None:
        offers.append("")
        route.fulfill(  # type: ignore[attr-defined]
            status=503, headers={"Retry-After": "1"}, content_type="application/json",
            body='{"detail": {"reason": "warming", "message": ""}}',
        )

    _live(app)
    app.page.route("**/api/offer*", answer)
    app.drive("failed")
    for _ in range(_repair_s(app) + 40):
        app.let_attempts_run(1)
        assert not app.banner_visible, f"told after {len(offers)} answers of a server that is starting"
    app.exhaust_recovery()
    assert app.banner_visible, "a server that never finishes starting is never told"


def test_a_message_a_silent_connection_does_not_take_goes_over_a_new_one_before_i_am_told(
    app: AppHarness,
) -> None:
    """The connection stands and says nothing of my message: it goes again, then over a new
    connection, and once more over one made when the server had its time. Only then am I told.

    Mutations: tell without a new connection -> RED; replace the connection at every try -> RED.
    """
    turn_id = _capture_turn(app)
    drawn = app.page.evaluate(_CLOCK)
    made: list[float] = []
    ends: list[int] = []
    for _ in range(2 * _repair_s(app)):
        if app.page.locator(_TOLD).count():
            break
        peers = _peers(app)
        sent = sum(m.get("phase") == "end" and m.get("turn_id") == turn_id for m in _audio_turns(app))
        app.let_attempts_run(1)
        if _peers(app) > peers:
            ends.append(sent)
            made.append((app.page.evaluate(_CLOCK) - drawn) / 1000)
            _connected(app)
        assert not app.banner_visible
    else:
        raise AssertionError(f"never told: connections made at {made}")

    assert len(made) == 2, f"new connections at {made}"
    assert made[0] < 60, f"a new connection was tried only at {made}"
    assert made[1] >= _repair_s(app), f"the last one was made before the server had its time: {made}"
    assert ends[0] == 2, f"sent {ends} times on the connections given up"
    last = [m for m in _audio_turns(app) if m.get("phase") == "end"]
    assert len(last) == 2, f"told after {len(last)} tries on the last connection"


def test_a_reply_that_is_playing_is_not_cut_off_for_a_message(app: AppHarness) -> None:
    """The new connection waits for the reply to end, and the text for the new connection, even
    past the server's own time. Mutations: replace the connection whatever is playing -> RED;
    judge by the last try and not by the connection it went over -> RED."""
    _capture_turn(app)
    app.page.evaluate("() => { replyPlaying = true; }")
    peers = _peers(app)
    app.let_attempts_run(_repair_s(app) + 30)
    assert _peers(app) == peers
    assert app.page.locator(_TOLD).count() == 0, "told while a new connection was still owed"

    app.page.evaluate("() => { replyPlaying = false; }")
    app.let_attempts_run(25)
    assert _peers(app) == peers + 1
    assert app.page.locator(_TOLD).count() == 0, "told while a new connection was still owed"


def test_a_message_i_was_told_of_still_goes_and_its_text_leaves_by_itself(app: AppHarness) -> None:
    """Mutation: leave it to the button -> RED, nothing is sent after the text."""
    turn_id = _capture_turn(app)
    for _ in range(2 * _repair_s(app)):
        if app.page.locator(_TOLD).count():
            break
        peers = _peers(app)
        app.let_attempts_run(1)
        if _peers(app) > peers:
            _connected(app)
    assert app.page.locator(_TOLD).count() == 1

    def ends() -> int:
        return sum(m.get("phase") == "end" for m in _audio_turns(app))

    told_at = ends()
    peers = _peers(app)
    app.let_attempts_run(30)
    assert ends() == told_at + 1, "nothing was tried behind the text"
    app.receive({"type": "audio_turn_ack", "turn_id": turn_id, "status": "retryable", "reason": "storage_full"})
    assert app.page.locator(_TOLD).count() == 1, "the text left for a try that did not work"
    app.let_attempts_run(570)
    assert ends() - told_at <= 6, f"{ends() - told_at} times in ten minutes"
    assert _peers(app) == peers, "connections were replaced for a message already told of"

    app.receive({
        "type": "audio_turn_ack", "turn_id": turn_id, "session_id": "test-session",
        "status": "accepted", "acceptance": "durable_audio",
    })
    assert app.page.locator(_TOLD).count() == 0, "the server has it and the text stayed"


def test_work_the_server_gave_up_on_is_told_at_the_end_and_its_text_leaves_by_itself(
    app: AppHarness,
) -> None:
    """Mutations: tell after so many tries -> RED; stop asking once told -> RED."""
    app.page.evaluate(_SERVER_GIVES_UP, ["failed", False])
    buttons = app.page.locator("#chat [data-voice-recovery] button")
    app.let_attempts_run(_repair_s(app) - 5)
    assert buttons.count() == 0, "told before the server had its time"
    app.let_attempts_run(45)
    assert buttons.count() == 1

    asked = len(app.page.evaluate("() => window.__asked"))
    app.let_attempts_run(600)
    more = len(app.page.evaluate("() => window.__asked")) - asked
    assert 3 <= more <= 6, f"asked {more} times in ten minutes"

    app.page.evaluate("""() => {
        window.__turns = [{id: 72, session_id: "test-session", client_turn_id: "recording", role: "user",
            text: "What I said", language: "en", has_audio: true, modality: "voice"}];
        api = async (path, options) => {
            if (options?.method === "POST") {
                window.__intake = {...window.__intake, status: "completed", revision: window.__intake.revision + 2,
                    retryable: false};
                return {status: "processing"};
            }
            return {turns: window.__intake.status === "completed" ? window.__turns : [], voice_intakes: [window.__intake]};
        };
    }""")
    app.let_attempts_run(320)
    assert buttons.count() == 0, "the server could do it again and nobody asked"
    assert app.page.locator("#chat .msg.user", has_text="What I said").count() == 1


def test_a_question_nobody_answers_is_told_at_the_end_and_still_asked(app: AppHarness) -> None:
    _a_question_the_server_could_not_answer(app)
    refused = app.page.locator("#chat .msg.assistant", has_text="couldn't be processed").nth(1)

    def asked() -> int:
        return sum(m.get("type") == "retry_reply" for m in app.sent())

    app.let_attempts_run(_repair_s(app) - 5)
    assert not refused.is_visible(), "told before the server had its time"
    app.let_attempts_run(45)
    assert refused.is_visible()
    told_at = asked()
    app.let_attempts_run(600)
    assert 3 <= asked() - told_at <= 6, f"asked {asked() - told_at} times in ten minutes"
    assert refused.is_visible()


def test_the_words_of_a_message_i_was_told_of_are_still_looked_for(app: AppHarness) -> None:
    """Ten minutes after the text. Mutation: end the search a while after telling -> RED."""
    turn_id = _capture_turn(app, session_id="session-durable")
    app.page.evaluate("""() => {
        window.__detail = {turns: [], voice_intakes: []};
        api = async () => window.__detail;
    }""")
    app.receive({
        "type": "audio_turn_ack", "turn_id": turn_id, "session_id": "session-durable",
        "status": "accepted", "acceptance": "durable_audio",
    })
    told_after = app.let_the_tries_run_out()
    assert told_after >= _repair_s(app) - 5, f"told after {told_after} s"
    app.let_attempts_run(600)
    app.page.evaluate("""(turn) => { window.__detail = {voice_intakes: [], turns: [{id: 71, session_id:
        "session-durable", client_turn_id: turn, role: "user", text: "I had a long day.", language: "en",
        has_audio: true, modality: "voice"}]}; }""", turn_id)
    app.let_attempts_run(20)
    assert app.page.locator(_TOLD).count() == 0, "the words were there and the text stayed"
    rows = app.page.locator("#chat .msg.user").all_text_contents()
    assert sum("I had a long day." in row for row in rows) == 1, rows
