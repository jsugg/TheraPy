"""A voice message keeps its dots while anything is still being done about it.

Field 2026-12-22: thirty seconds after it was spoken a message read "this one reached
me, but I couldn't answer it" with a "Try again", while the server held it and was
answering it. The text came from a clock on the page, not from the server.

The rule now, one place (`Reconnect.gaveUp`): the app does by itself what the button would
do and more, and says so only when it gives up, with nothing left to try. While the
connection itself is being repaired only the banner speaks, so there is one button at most.
No message waits for ever unsaid.
"""

from __future__ import annotations

from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_voice_turn_terminal_disposition import (
    _audio_turns,  # pyright: ignore[reportPrivateUsage]
    _begin_turn,  # pyright: ignore[reportPrivateUsage]
    _capture_turn,  # pyright: ignore[reportPrivateUsage]
    _end_turn,  # pyright: ignore[reportPrivateUsage]
    _the_page_reloads_holding_my_message,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.voice_capture_observer import (
    observe_native_capture,
    wait_for_capture_progress,
)

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]

_SESSION = "session-durable"
_WORDS = "I had a long day."
_FAILING_READS = {
    "error": "async () => { window.__reads += 1; throw new Error('unreachable'); }",
    "unreported": "async () => { window.__reads += 1; return {turns: [], voice_intakes: []}; }",
    "hung": "async () => { window.__reads += 1; return new Promise(() => {}); }",
}
#: What the person can read or press about a message or the connection, now.
_ON_SCREEN = """() => {
    const shown = element => element && !element.closest("[hidden]") && element.checkVisibility();
    const buttons = [...document.querySelectorAll("#chat .msg button, #network-banner button, .turn-banner button")]
        .filter(button => shown(button) && !button.matches("[data-voice-undelivered-discard]"));
    const bubbles = [...document.querySelectorAll("#chat .msg.user")];
    return {
        buttons: buttons.map(button => button.textContent.trim()),
        dots: bubbles.filter(b => shown(b.querySelector(".voice-status-dots"))).length,
        told: bubbles.filter(b => b.dataset.voiceRetryable || b.dataset.voiceUndelivered).length,
        turn: document.getElementById("turn-status").textContent,
        banner: shown(document.getElementById("network-banner")),
        toast: document.querySelector(".toast")?.textContent ?? "",
    };
}"""


def _on_screen(app: AppHarness) -> dict[str, object]:
    return cast("dict[str, object]", app.page.evaluate(_ON_SCREEN))


def _accepted(app: AppHarness, reads: str) -> str:
    """One message the server has taken; `reads` answers each look at how it is doing."""
    turn_id = _capture_turn(app, session_id=_SESSION)
    app.page.evaluate(f"() => {{ window.__reads = 0; api = {reads}; }}")
    app.receive({
        "type": "audio_turn_ack", "turn_id": turn_id, "session_id": _SESSION,
        "status": "accepted", "acceptance": "durable_audio",
    })
    return turn_id


def _reads(app: AppHarness) -> int:
    return int(app.page.evaluate("() => window.__reads"))


def test_a_message_the_server_is_working_on_keeps_its_dots_however_long_it_takes(
    app: AppHarness,
) -> None:
    """Window: six minutes of "processing", asked after every two seconds. Mutations: tell on the
    page's clock -> RED; let a read arrange the next one while it is still going -> RED, thousands
    of requests to a server that is behind."""
    turn_id = _accepted(app, """async () => {
        window.__reads += 1;
        return {turns: window.__turns ?? [], voice_intakes: [{
            turn_id: [...pendingDurableAudioTurns.keys()][0] ?? window.__turnId,
            session_id: "session-durable", ordinal: 1, revision: 1,
            status: "processing", outcome: null,
        }]};
    }""")

    for _ in range(36):
        app.let_attempts_run(10)
        now = _on_screen(app)
        assert (now["dots"], now["told"], now["buttons"], now["turn"]) == (1, 0, [], ""), now
    assert 60 < _reads(app) < 200, f"my message was asked after {_reads(app)} times"

    app.page.evaluate("""([turn, words]) => {
        window.__turnId = turn;
        window.__turns = [{id: 71, session_id: "session-durable", client_turn_id: turn, role: "user",
            text: words, language: "en", has_audio: true, modality: "voice"}];
    }""", [turn_id, _WORDS])
    app.let_attempts_run(5)
    assert app.page.locator("#chat .msg.user", has_text=_WORDS).count() == 1


@pytest.mark.parametrize("silence", sorted(_FAILING_READS))
def test_a_message_nobody_can_answer_for_is_told_when_the_app_gives_up_and_one_press_asks_again(
    app: AppHarness, silence: str
) -> None:
    """The bound on the wait. Mutations: never tell -> RED; tell at the first failed read -> RED."""
    _accepted(app, _FAILING_READS[silence])
    app.let_attempts_run(180)
    waiting = _on_screen(app)
    assert (waiting["dots"], waiting["told"], waiting["buttons"]) == (1, 0, []), waiting

    app.let_the_tries_run_out(within=60)

    told = _on_screen(app)
    assert _reads(app) >= 10
    assert (told["told"], told["buttons"], told["turn"]) == (1, ["Try again"], ""), told

    asked = _reads(app)
    app.page.locator("#chat [data-voice-retryable] button").click()
    assert _reads(app) == asked + 1, "the button asked nobody"
    app.let_attempts_run(20)
    again = _on_screen(app)
    assert (again["dots"], again["told"], again["buttons"]) == (1, 0, []), again


def test_a_message_no_one_confirms_is_sent_again_by_itself_and_only_then_told(
    app: AppHarness,
) -> None:
    """A channel that is open and silent. The recording goes again on its own, whole, and
    stays on the phone. Mutations: tell at the old bound -> RED; never resend -> RED."""
    turn_id = _capture_turn(app)
    once = len(_audio_turns(app))

    peers = 1
    for _ in range(100):
        app.let_attempts_run(1)
        if app.page.evaluate("() => window.__rtc.peers.length") > peers:
            peers += 1
            app.await_connection_attempt()
            app.open_channel()
            app.drive("connected")
    waiting = _on_screen(app)
    sent = [message for message in app.sent_on_every_peer() if message.get("type") == "audio_turn"]
    assert (waiting["dots"], waiting["told"], waiting["buttons"], waiting["turn"]) == (1, 0, [], ""), waiting
    ends = [message for message in sent if message.get("phase") == "end"]
    assert 4 <= len(ends) <= 7, f"sent {len(ends)} times in 100 s"
    assert len(sent) == once * len(ends), "a resend was not the whole message"
    assert {message.get("turn_id") for message in sent} == {turn_id}

    app.let_the_tries_run_out(within=200)
    told = _on_screen(app)
    assert (told["told"], told["buttons"], told["turn"]) == (1, ["Try again"], ""), told
    assert app.page.evaluate("(id) => audioTurnOutbox.has(id)", turn_id), "the recording was let go"


def test_what_i_say_after_a_message_no_one_confirms_does_not_wait_for_it(app: AppHarness) -> None:
    """Said right after it, and sent whole at the first message's first failed try, not when the
    person is told. Mutation: keep the later one behind the first -> RED, only its `begin` goes."""
    first = _capture_turn(app)
    observe_native_capture(app)
    _begin_turn(app)
    wait_for_capture_progress(app, nonzero=True)
    app.page.wait_for_timeout(400)
    _end_turn(app)

    def heard() -> list[object]:
        return [m.get("phase") for m in _audio_turns(app) if m.get("turn_id") != first and m.get("pcm")]

    app.let_attempts_run(3)
    assert not heard(), "the order was given up before the first message had its time"
    for _ in range(60):
        if heard():
            break
        app.let_attempts_run(1)
        app.page.wait_for_timeout(100)
    assert heard(), "a minute on, what I said next was still waiting"


@pytest.mark.parametrize("held", ["by_the_phone", "by_the_server"])
def test_while_the_connection_is_down_only_the_banner_ever_speaks(
    app: AppHarness, held: str
) -> None:
    """One button at most, from the drop to long after the banner. The message had even been
    told before the connection failed: its text goes back to dots under the banner.
    Mutations: let the message count its tries during an outage -> RED, two buttons; let a read
    that failed with the rest say so -> RED, a notice that blames my network."""
    if held == "by_the_phone":
        _capture_turn(app)
    else:
        _accepted(app, _FAILING_READS["error"])
    app.let_the_tries_run_out()
    assert _on_screen(app)["buttons"] == ["Try again"]

    app.break_endpoint("/api/offer")
    app.break_endpoint("/api/resumable")
    app.drive("failed")
    now: dict[str, object] = {}
    for _ in range(80):
        app.let_attempts_run(5)
        now = _on_screen(app)
        assert len(cast("list[str]", now["buttons"])) <= 1, f"two buttons for one fault: {now}"
        assert now["toast"] == "", f"a second text for one fault: {now}"
    assert (now["banner"], now["told"], now["dots"]) == (True, 0, 1), now


def test_a_reload_during_the_wait_neither_tells_nor_forgets(app: AppHarness) -> None:
    """The wait outlives the page: its beginning is kept, so a reload cannot make it endless,
    and it is no failure either. Mutation: a restored message is told by its age -> RED."""
    turn_id = _capture_turn(app)
    app.let_attempts_run(60)
    _the_page_reloads_holding_my_message(app)
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-open',"
        " {detail: {sessionId: 'test-session'}}))"
    )
    app.page.locator(f'#chat .msg.user[data-client-turn-id="{turn_id}"]').wait_for(state="attached", timeout=5000)

    back = _on_screen(app)
    age = app.page.evaluate("(id) => pendingAgeMs(audioTurnOutbox.get(id)?.pendingSince)", turn_id)
    assert (back["dots"], back["told"], back["buttons"]) == (1, 0, []), back
    assert age >= 60_000, "the reload made the wait start over"
    app.let_the_tries_run_out()
