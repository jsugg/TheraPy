"""No error text for a fault the app can repair by itself.

The owner's rule, 2026-12-23: "Not throwing error messages to the user when the problem is
recoverable". A read that failed is read again, a message the server would not have now is
sent again, work the server gave up on is asked for again, each after the shared pauses
(`Reconnect.patience`). The words that used to come at once come only when the app gives up
(`Reconnect.gaveUp`), so that nobody waits for ever untold.
"""

from __future__ import annotations

from typing import cast

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_voice_turn_terminal_disposition import (
    _audio_turns,  # pyright: ignore[reportPrivateUsage]
    _capture_turn,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.voice_capture_observer import (
    observe_native_capture,
    wait_for_capture_progress,
)

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]

_SESSION = "test-session"
_PATH = f"/api/sessions/{_SESSION}"
_NOW = """() => {
    const shown = element => element && !element.closest("[hidden]") && element.checkVisibility();
    return {
        toast: document.querySelector(".toast")?.textContent ?? "",
        banner: shown(document.getElementById("network-banner")),
        buttons: [...document.querySelectorAll("#chat button.voice-unsent-send, #chat .transcript-retry button")]
            .filter(shown).length,
        notices: document.querySelectorAll("[data-voice-storage-full], [data-voice-recovery-unavailable]").length,
        dots: [...document.querySelectorAll("#chat .voice-status-dots")].filter(shown).length,
        turn: document.getElementById("turn-status").textContent,
        texts: [...document.querySelectorAll("#chat .msg")].map(e => e.textContent),
    };
}"""


def _now(app: AppHarness) -> dict[str, object]:
    return cast("dict[str, object]", app.page.evaluate(_NOW))


def _nothing_is_said(app: AppHarness, seconds: int, *, dots: int = 0) -> None:
    for _ in range(seconds // 5):
        app.let_attempts_run(5)
        now = _now(app)
        said = {key: now[key] for key in ("toast", "banner", "buttons", "notices", "turn")}
        assert said == {"toast": "", "banner": False, "buttons": 0, "notices": 0, "turn": ""}, now
        assert now["dots"] == dots, now


def _a_stored_conversation(app: AppHarness) -> None:
    app.api["/api/resumable"] = {"session_id": _SESSION}
    app.api[_PATH] = {
        "session": {"id": _SESSION, "title": "Yesterday", "ended_at": None},
        "turns": [{
            "id": 5, "session_id": _SESSION, "role": "assistant", "text": "Hello again.",
            "language": "en", "modality": "text",
        }],
        "voice_intakes": [],
    }


def _hello(app: AppHarness) -> int:
    return app.page.locator("#chat .msg", has_text="Hello again.").count()


def test_opening_the_app_while_the_server_is_away_says_nothing_and_lands_when_it_is_back(
    app: AppHarness,
) -> None:
    """Mutation: say it at the first failure -> RED. The words blamed my network."""
    _a_stored_conversation(app)
    app.break_endpoint("/api/resumable")
    app.reopen()
    _nothing_is_said(app, 120)

    app.repair_endpoint("/api/resumable")
    app.let_attempts_run(8)

    assert _hello(app) == 1, "the server was back and the page never opened my conversation"


def test_opening_the_app_with_no_server_for_minutes_is_told_once(app: AppHarness) -> None:
    app.break_endpoint("/api/resumable")
    app.reopen()
    seen = [False]
    for _ in range(300):
        app.let_attempts_run(1)
        seen.append(_now(app)["toast"] != "")
    assert sum(now and not before for before, now in zip(seen, seen[1:], strict=False)) == 1


def test_a_conversation_no_server_answers_for_is_read_again_until_it_is_there(app: AppHarness) -> None:
    """Mutation: offer the button at the first failure -> RED."""
    _a_stored_conversation(app)
    app.break_endpoint(_PATH)
    app.page.evaluate("(id) => { void readConversation(id); }", _SESSION)
    _nothing_is_said(app, 120)

    app.let_attempts_run(95)
    assert _now(app)["buttons"] == 1, "nobody ever said that my conversation did not load"

    app.repair_endpoint(_PATH)
    app.let_attempts_run(8)
    assert (_hello(app), _now(app)["buttons"]) == (1, 0), "the page stopped trying behind its own button"


def test_a_conversation_the_server_refuses_is_told_at_once(app: AppHarness) -> None:
    """An answer is not an outage: asking again changes nothing."""
    app.break_endpoint(_PATH, status=403)
    app.page.evaluate("(id) => { void readConversation(id); }", _SESSION)
    app.let_attempts_run(1)
    assert _now(app)["buttons"] == 1


@pytest.mark.parametrize("reason", ["warming", "storage_full", "storage_unavailable", "incomplete"])
def test_a_message_the_server_would_not_have_now_goes_again_by_itself(app: AppHarness, reason: str) -> None:
    """The page holds all of it. It used to say that it could not be answered and that recording
    was paused, or to ask me to say it again. Mutation: settle it at the refusal -> RED."""
    turn_id = _capture_turn(app, session_id=_SESSION)
    refusal: dict[str, object] = {
        "type": "audio_turn_ack", "turn_id": turn_id, "reason": reason,
        "status": "rejected" if reason == "incomplete" else "retryable",
    }
    whole = len(_audio_turns(app))

    def ends() -> int:
        return sum(message.get("phase") == "end" for message in _audio_turns(app))

    app.receive(refusal)
    _nothing_is_said(app, 5, dots=1)
    assert ends() == 2, "it did not go again within seconds"
    assert len(_audio_turns(app)) == 2 * whole, "it did not go again whole"

    answered = 1
    for _ in range(120):
        if ends() > answered:
            answered = ends()
            app.receive(refusal)
        app.let_attempts_run(1)
        assert (_now(app)["buttons"], _now(app)["notices"]) == (0, 0), _now(app)
    assert 4 <= ends() <= 12, f"sent {ends()} times in two minutes"
    for _ in range(130):
        if ends() > answered:
            answered = ends()
            app.receive(refusal)
        app.let_attempts_run(1)
    assert _now(app)["buttons"] == 1, "refused for minutes, and nobody was told"
    assert app.page.evaluate("(id) => audioTurnOutbox.has(id)", turn_id), "the recording was let go"


_SERVER_GIVES_UP = """([status, accepted]) => {
    setOpenSession("test-session");
    addMessage("user", "An earlier message", "en", {id: 70, session_id: "test-session"});
    if (status === "audio_failed") addMessage("assistant", "The written reply", "en", {id: 71, session_id: "test-session"});
    window.__asked = [];
    window.__intake = {turn_id: "recording", session_id: "test-session", ordinal: 1, status, revision: 4,
        retryable: true};
    api = async (path, options) => {
        if (options?.method !== "POST") return {turns: window.__turns ?? [], voice_intakes: [window.__intake]};
        window.__asked.push(JSON.parse(options.body).revision);
        if (!accepted) throw Object.assign(new Error("away"), {status: 503});
        window.__intake = {...window.__intake, status: "processing", revision: window.__intake.revision + 1, retryable: false};
        return {status: "processing"};
    };
    reconcileDurableVoiceIntakeHistory([window.__intake]);
}"""


@pytest.mark.parametrize("status", ["failed", "audio_failed"])
def test_work_the_server_gave_up_on_is_asked_for_again_by_the_page(app: AppHarness, status: str) -> None:
    """It holds the recording. A message shows its dots meanwhile and a written reply stands by
    itself. Mutation: show the button at once -> RED."""
    app.page.evaluate(_SERVER_GIVES_UP, [status, True])
    dots = int(status == "failed")
    assert (_now(app)["buttons"], _now(app)["dots"]) == (0, dots), _now(app)

    app.let_attempts_run(3)

    assert app.page.evaluate("() => window.__asked") == [4], "the page never asked again"
    _nothing_is_said(app, 60, dots=dots)
    app.page.evaluate("""() => {
        window.__intake = {...window.__intake, status: "completed", revision: 6};
        window.__turns = [{id: 72, session_id: "test-session", client_turn_id: "recording", role: "user",
            text: "What I said", language: "en", has_audio: true, modality: "voice"}];
    }""")
    app.let_attempts_run(20)
    now = _now(app)
    assert (now["buttons"], now["dots"]) == (0, 0), now
    assert sum("What I said" in text for text in cast("list[str]", now["texts"])) == 1, now


@pytest.mark.parametrize("brought_by", ["channel", "read"])
def test_the_words_of_a_message_heard_at_the_second_try_take_the_place_of_its_dots(
    app: AppHarness, brought_by: str
) -> None:
    """The words come before the reply is written. The message stood there twice until then: its
    dots, and below them its words. Mutation: leave the dots to the end of the work -> RED."""
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": _SESSION}
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate(_SERVER_GIVES_UP, ["failed", True])
    app.page.evaluate("""() => addMessage("user", "Said after it", "en", {id: 80, session_id: "test-session"})""")
    app.let_attempts_run(3)
    assert app.page.evaluate("() => window.__asked") == [4]

    words = {
        "id": 72, "session_id": _SESSION, "role": "user", "text": "What I said", "language": "en",
        "has_audio": True, "modality": "voice",
    }
    if brought_by == "channel":
        app.receive({"type": "transcript", "turn_id": "recording", "client_turn_id": "recording", **words})
    else:
        app.page.evaluate("(turn) => { window.__turns = [turn]; }", {**words, "client_turn_id": "recording"})
        app.let_attempts_run(3)

    mine = cast("list[str]", app.page.evaluate(
        "() => [...document.querySelectorAll('#chat .msg.user')].map(e => e.textContent)"
    ))
    assert len(mine) == 3, mine
    assert ["An earlier" in mine[0], "What I said" in mine[1], "Said after" in mine[2]] == [True] * 3, mine


@pytest.mark.parametrize("status", ["failed", "audio_failed"])
def test_work_that_keeps_failing_is_told_in_the_end_with_one_button(app: AppHarness, status: str) -> None:
    """Mutation: ask for ever in silence -> RED."""
    app.page.evaluate(_SERVER_GIVES_UP, [status, False])
    _nothing_is_said(app, 120, dots=int(status == "failed"))

    app.let_attempts_run(120)

    assert _now(app)["buttons"] == 1, _now(app)
    asked = len(app.page.evaluate("() => window.__asked"))
    app.page.locator("#chat [data-voice-recovery] button").click()
    app.let_attempts_run(1)
    assert len(app.page.evaluate("() => window.__asked")) == asked + 1, "the button asked nobody"
    assert _now(app)["buttons"] == 0, "asked again, and the button still stood there"


def test_a_message_that_cannot_be_saved_on_the_device_is_sent_and_nothing_is_said(app: AppHarness) -> None:
    """It used to say that recording was paused. Mutation: show that notice -> RED."""
    posted: list[str] = []

    def accept(route: Route) -> None:
        posted.append(route.request.url)
        route.fulfill(status=202, content_type="application/json", body='{"status": "accepted"}')

    app.page.route("**/api/sessions/*/voice-turns/*", accept)
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": _SESSION}
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    observe_native_capture(app)
    app.page.evaluate("() => { captureRecoveryStore.stagePublication = async () => null; }")
    app.page.evaluate("() => document.dispatchEvent(new CustomEvent('therapy:voice-start', {detail: {mode: 'tap'}}))")
    wait_for_capture_progress(app, nonzero=True)
    app.page.wait_for_timeout(400)
    app.page.evaluate("() => document.dispatchEvent(new CustomEvent('therapy:voice-end', {detail: {cancelled: false}}))")

    for _ in range(75):
        app.let_attempts_run(1)
        # The capture worker, on real time, gives the page 11 s to take a recording.
        app.page.wait_for_timeout(200)
        assert _now(app)["notices"] == 0, _now(app)
        if posted:
            break
    assert len(posted) == 1, "a message that could not be saved was never sent"


def _a_question_the_server_could_not_answer(app: AppHarness) -> None:
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": _SESSION}
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate("""() => {
        const row = (role, id, text, extra = {}) => addMessage(role, text, "en", {id, session_id: "test-session", ...extra});
        row("user", 60, "An old question");
        row("assistant", 61, "Your question couldn't be processed.", {retry_user_turn_id: 60});
        row("user", 62, "Are you there?");
        row("assistant", 63, "Your question couldn't be processed.", {retry_user_turn_id: 62});
    }""")


def _asked_again(app: AppHarness) -> list[object]:
    return [m.get("user_turn_id") for m in app.sent() if m.get("type") == "retry_reply"]


def test_a_question_the_server_could_not_answer_is_asked_again_without_a_word(app: AppHarness) -> None:
    """Only the newest one: an old conversation is not answered days later.
    Mutation: leave it to the button -> RED."""
    _a_question_the_server_could_not_answer(app)
    refused = app.page.locator("#chat .msg.assistant", has_text="couldn't be processed")
    app.let_attempts_run(3)
    assert [refused.nth(index).is_visible() for index in range(2)] == [True, False]
    assert _asked_again(app) == [62]

    app.receive({"type": "retry_reply_status", "session_id": _SESSION, "failed_turn_id": 63, "status": "accepted"})
    app.let_attempts_run(30)
    assert _asked_again(app) == [62], "it was asked again while it was being answered"
    assert not refused.nth(1).is_visible()


def test_a_question_nobody_answers_for_minutes_is_told(app: AppHarness) -> None:
    _a_question_the_server_could_not_answer(app)
    refused = app.page.locator("#chat .msg.assistant", has_text="couldn't be processed").nth(1)
    app.let_attempts_run(120)
    assert not refused.is_visible()
    app.let_attempts_run(120)
    assert refused.is_visible()
    assert refused.locator("button").count() == 1
