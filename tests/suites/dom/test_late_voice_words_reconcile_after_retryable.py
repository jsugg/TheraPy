"""Late words are found without a click, after my message was told unanswered.

A message is told only once the app gives up on it (`Reconnect.gaveUp`). The looks go on
after that: words filed meanwhile are drawn, and a server that says it is working on the
message after all takes the text back to dots.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.voice_capture_observer import wait_until_heard

_SESSION = "test-session"
_WORDS = "My words became durable after the empty resume."

pytestmark = [pytest.mark.dom, pytest.mark.usefixtures("speaking_microphone")]


def _told_unanswered(app: AppHarness) -> str:
    """Send one turn, have the server take it and then know nothing of it, until I am told."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate("""() => document.dispatchEvent(new CustomEvent(
        'therapy:voice-start', {detail: {mode: 'tap'}}))""")
    wire = app.page.wait_for_function("""() => {
        const channel = window.__rtc.channel();
        return channel?.sent.map(JSON.parse).some(m => m.type === 'audio_turn' && m.phase === 'begin')
            && channel;
    }""")
    wait_until_heard(app)
    app.page.wait_for_timeout(400)
    app.page.evaluate("""() => document.dispatchEvent(new CustomEvent(
        'therapy:voice-end', {detail: {cancelled: false}}))""")
    receipt = app.page.wait_for_function("""channel => {
        const frames = channel.sent.map(JSON.parse).filter(m => m.type === 'audio_turn');
        const end = frames.findIndex(m => m.phase === 'end');
        if (channel !== window.__rtc.channel()) return {channelChanged: true};
        if (end < 0) return false;
        const [begin, ...chunks] = frames.slice(0, end);
        const id = begin?.turn_id;
        const entry = audioTurnOutbox.get(id);
        const draft = typeof captureRecoveryStore === 'undefined' ? null
            : captureRecoveryStore?.items().find(({record}) => record.ids.includes(id))?.record.effect;
        return {
            id, session: begin?.session_id, endSeq: frames[end].seq,
            complete: begin?.phase === 'begin' && frames[end].turn_id === id && chunks.length > 0
                && chunks.every(m => m.turn_id === id && m.phase === 'chunk' && m.pcm),
            outboxSession: entry?.sessionId,
            reason: draft?.reason, disposition: draft?.disposition,
        };
    }""", arg=wire).json_value()
    turn = receipt.get("id")
    assert isinstance(turn, str), receipt
    assert turn, receipt
    assert receipt.get("session") == receipt.get("outboxSession") == _SESSION, receipt
    assert receipt["complete"], receipt
    assert (receipt.get("endSeq") or 0) > 1, receipt
    app.page.evaluate("""() => {
        window.__reads = 0;
        window.__activeReads = 0;
        window.__maxActiveReads = 0;
        window.__holdRead = false;
        window.__lateDetail = {turns: [], voice_intakes: []};
        api = async (_path, {signal} = {}) => {
            window.__reads++;
            window.__activeReads++;
            window.__maxActiveReads = Math.max(window.__maxActiveReads, window.__activeReads);
            try {
                if (window.__holdRead) return await new Promise((resolve, reject) => {
                    window.__resolveStatus = resolve;
                    signal?.addEventListener('abort', () => reject(
                        new DOMException('Aborted', 'AbortError')), {once: true});
                });
                return structuredClone(window.__lateDetail);
            } finally { window.__activeReads--; }
        };
    }""")
    accepted = wire.evaluate("""(channel, ack) => {
        const id = ack.turn_id;
        if (channel !== window.__rtc.channel() || audioTurnOutbox.get(id)?.ackChannel !== channel) {
            return {channelChanged: true};
        }
        window.__rtc.deliver(ack);
        const pending = pendingDurableAudioTurns.get(id);
        return {
            session: pending?.sessionId, queued: audioTurnOutbox.has(id),
            transcribing: pending?.bubble?.isConnected && pending.bubble.dataset.voiceTranscribing === 'true',
        };
    }""", {
        "type": "audio_turn_ack", "turn_id": turn, "session_id": _SESSION,
        "status": "accepted", "acceptance": "durable_audio",
    })
    assert accepted == {"session": _SESSION, "queued": False, "transcribing": True}, (receipt, accepted)
    app.let_the_tries_run_out()
    app.page.evaluate("""() => {
        window.__reads = 0;
        window.__revived = false;
        new MutationObserver(() => {
            window.__revived ||= !!document.querySelector(
                '#chat [data-voice-pending], #chat [data-voice-processing]');
        }).observe(document.querySelector('#chat'), {
            subtree: true, childList: true, attributes: true,
        });
    }""")
    return turn


def _working_on(turn: str) -> list[dict[str, object]]:
    return [{
        "turn_id": turn, "session_id": _SESSION, "ordinal": 1, "status": "processing", "age_ms": 0,
    }]


def _the_server_says(app: AppHarness, turn: str, *, words: bool = False, working: bool = False) -> None:
    app.page.evaluate(
        "([turns, intakes]) => { window.__lateDetail = {turns, voice_intakes: intakes}; }",
        [
            [{
                "id": 71, "session_id": _SESSION, "client_turn_id": turn,
                "role": "user", "text": _WORDS, "language": "en", "has_audio": True,
            }] if words else [],
            _working_on(turn) if working else [],
        ],
    )


def _reads(app: AppHarness) -> int:
    return int(app.page.evaluate("() => window.__reads"))


def _told(app: AppHarness, turn: str) -> bool:
    return bool(app.page.evaluate("""(turn) => {
        const bubbles = document.querySelectorAll(`#chat [data-client-turn-id='${turn}']`);
        return bubbles.length === 1 && bubbles[0].dataset.voiceRetryable === 'true'
            && bubbles[0].querySelectorAll('button').length === 1;
    }""", turn))


@pytest.mark.fake_clock
def test_words_filed_after_i_was_told_render_without_another_return_or_click(
    app: AppHarness,
) -> None:
    turn = _told_unanswered(app)
    app.let_attempts_run(20)
    assert _reads(app) >= 1, "telling me stopped the search"
    _the_server_says(app, turn, words=True)
    app.let_attempts_run(20)
    canonical = app.page.locator(f".msg.user[data-client-turn-id='{turn}'][data-turn-id='71']")
    assert canonical.count() == 1
    assert _WORDS in (canonical.text_content() or "")
    assert app.page.locator("[data-voice-retryable], [data-voice-pending]").count() == 0
    assert not app.page.evaluate("() => window.__revived")
    stopped = _reads(app)
    app.let_attempts_run(40)
    assert _reads(app) == stopped, "canonical words did not stop status reads"


@pytest.mark.fake_clock
def test_a_server_that_is_working_on_it_after_all_takes_the_text_back(app: AppHarness) -> None:
    """A recording the server is working on is never called unanswered, told before or not.
    Mutation: let a told message stay told -> RED."""
    turn = _told_unanswered(app)
    _the_server_says(app, turn, working=True)
    app.let_attempts_run(20)
    assert not _told(app, turn), "the server is working on it and it still reads as unanswered"
    assert app.page.locator("#chat .voice-status-dots").count() == 1
    app.let_attempts_run(200)
    assert app.page.locator("#chat [data-voice-retryable]").count() == 0
    _the_server_says(app, turn, words=True)
    app.let_attempts_run(5)
    assert app.page.locator("#chat .msg.user", has_text=_WORDS).count() == 1


@pytest.mark.fake_clock
def test_a_same_session_transcript_repaint_keeps_reconciliation_running(app: AppHarness) -> None:
    turn = _told_unanswered(app)
    app.page.evaluate("""(intakes) => {
        resetTranscript(true);
        setOpenSession('test-session');
        reconcileDurableVoiceIntakeHistory(intakes);
    }""", _working_on(turn))
    before = _reads(app)
    app.let_attempts_run(20)
    assert _reads(app) > before, "a same-session repaint stopped late-word recovery"


@pytest.mark.fake_clock
def test_background_reads_keep_one_retry_button(app: AppHarness) -> None:
    """A read that changes nothing must not repaint: live regions re-announce, focus drops."""
    turn = _told_unanswered(app)
    app.page.evaluate("""(turn) => {
        const bubble = document.querySelector(`[data-client-turn-id='${turn}']`);
        window.__retryButton = bubble.querySelector('button');
        window.__retryButton.focus();
        window.__bubbleMutations = [];
        new MutationObserver((records) => {
            window.__bubbleMutations.push(...records.map((r) => r.type));
        }).observe(bubble, {
            subtree: true, childList: true, characterData: true, attributes: true,
        });
    }""", turn)
    app.let_attempts_run(80)
    assert _reads(app) >= 4
    state = app.page.evaluate("""(turn) => ({
        connected: !!window.__retryButton?.isConnected,
        buttons: document.querySelectorAll(`[data-client-turn-id='${turn}'] button`).length,
        focused: document.activeElement === window.__retryButton,
        mutations: window.__bubbleMutations,
    })""", turn)
    assert state == {"connected": True, "buttons": 1, "focused": True, "mutations": []}, (
        f"a background read repainted the retryable bubble: {state}"
    )


@pytest.mark.fake_clock
def test_leaving_and_returning_resumes_reconciliation(app: AppHarness) -> None:
    """Leaving pauses the search; reopening the conversation alone restarts it."""
    turn = _told_unanswered(app)
    app.page.evaluate("() => resetTranscript()")
    before = _reads(app)
    app.let_attempts_run(40)
    assert _reads(app) == before, "the search kept reading while the conversation was closed"
    app.page.evaluate("""(intakes) => {
        setOpenSession('test-session');
        reconcileDurableVoiceIntakeHistory(intakes);
    }""", _working_on(turn))
    app.let_attempts_run(20)
    assert _reads(app) > before, "leaving and returning stopped late-word recovery"
    assert app.page.locator(f"#chat [data-client-turn-id='{turn}']").count() == 1
    assert app.page.locator("#chat button.voice-unsent-send").count() == 0


@pytest.mark.fake_clock
def test_a_session_change_stops_background_reads(app: AppHarness) -> None:
    _told_unanswered(app)
    app.let_attempts_run(20)
    assert _reads(app) >= 1
    app.page.evaluate("() => setOpenSession('a-different-session')")
    stopped = _reads(app)
    app.let_attempts_run(40)
    assert _reads(app) == stopped


@pytest.mark.fake_clock
@pytest.mark.parametrize("status", ["completed", "unheard", "failed", "audio_failed"])
def test_a_terminal_intake_stops_background_reads(app: AppHarness, status: str) -> None:
    turn = _told_unanswered(app)
    app.page.evaluate("""([turn, status]) => { window.__lateDetail.voice_intakes = [{
        turn_id: turn, session_id: 'test-session', ordinal: 1, status, age_ms: 0,
    }]; }""", [turn, status])
    app.let_attempts_run(20)
    assert _reads(app) >= 1
    assert app.page.evaluate("""(turn) => !pendingDurableAudioTurns.has(turn)
        || !!pendingDurableAudioTurns.get(turn).status""", turn)
    stopped = _reads(app)
    app.let_attempts_run(40)
    assert _reads(app) == stopped
    assert not app.page.evaluate("() => window.__revived")


@pytest.mark.fake_clock
def test_hung_status_reads_are_deduplicated_and_stale_words_cannot_change_session(
    app: AppHarness,
) -> None:
    turn = _told_unanswered(app)
    app.page.evaluate("() => { window.__holdRead = true; }")
    for _ in range(20):
        if _reads(app):
            break
        app.let_attempts_run(1)
    assert _reads(app) == 1
    app.page.evaluate("""(turn) => {
        void refreshDurableVoiceStatus(turn);
        void refreshDurableVoiceStatus(turn, {requested: true});
    }""", turn)
    assert _reads(app) == 1, "overlapping status reads were not coalesced"
    app.let_attempts_run(25)
    assert _reads(app) >= 2, "a timed-out read permanently stopped recovery"
    assert app.page.evaluate("() => window.__maxActiveReads") == 1
    app.page.evaluate("""([turn, words]) => {
        setOpenSession('a-different-session');
        window.__resolveStatus({turns: [{id: 71, session_id: 'test-session',
            client_turn_id: turn, role: 'user', text: words}], voice_intakes: []});
    }""", [turn, _WORDS])
    stopped = _reads(app)
    app.let_attempts_run(40)
    assert _reads(app) == stopped
    assert app.page.get_by_text(_WORDS).count() == 0


@pytest.mark.fake_clock
def test_the_reads_go_on_slowly_after_i_was_told(app: AppHarness) -> None:
    """Told, and the server still knows nothing of it: the search goes on, seldom, and so does
    the button. Mutation: end the search a while after telling -> RED."""
    turn = _told_unanswered(app)
    app.let_attempts_run(130)
    first = _reads(app)
    assert 6 <= first <= 12, "background reads need both progress and a bounded cadence"
    app.let_attempts_run(130)
    assert 6 <= _reads(app) - first <= 12
    assert _told(app, turn), "the way back went with the search"
    asked = _reads(app)
    app.page.locator(f"#chat [data-client-turn-id='{turn}'] button").click()
    assert _reads(app) == asked + 1


@pytest.mark.fake_clock
def test_a_server_that_goes_silent_mid_work_is_given_the_whole_patience_again(
    app: AppHarness,
) -> None:
    """The last "processing" starts the count again; without another, I am told in the end."""
    turn = _told_unanswered(app)
    _the_server_says(app, turn, working=True)
    app.let_attempts_run(60)
    _the_server_says(app, turn)
    app.let_attempts_run(190)
    assert not _told(app, turn), "told while the server's last word was still fresh"
    app.let_the_tries_run_out(within=60)
