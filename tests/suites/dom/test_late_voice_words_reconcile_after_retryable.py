"""Late headless recognition is reconciled after an empty resume, without a click."""

from __future__ import annotations

import pytest

from tests.suites.dom.capture_clock_diagnostics import capture_clock_observation
from tests.suites.dom.harness import AppHarness
from tests.suites.dom.voice_capture_observer import wait_until_heard

_SESSION = "test-session"
_WORDS = "My words became durable after the empty resume."

pytestmark = [pytest.mark.dom, pytest.mark.usefixtures("speaking_microphone")]


def _empty_resume_after_the_deadline(app: AppHarness) -> str:
    """Send a reliable turn, then resume with acceptance but no canonical words."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate("""() => document.dispatchEvent(new CustomEvent(
        'therapy:voice-start', {detail: {mode: 'tap'}}))""")
    app.page.wait_for_function("""() => (window.__rtc.channel()?.sent || [])
        .map(JSON.parse).some((m) => m.type === 'audio_turn' && m.phase === 'begin')""")
    wait_until_heard(app)
    app.page.wait_for_timeout(400)
    app.page.evaluate("""() => document.dispatchEvent(new CustomEvent(
        'therapy:voice-end', {detail: {cancelled: false}}))""")
    app.page.wait_for_function("""() => (window.__rtc.channel()?.sent || [])
        .map(JSON.parse).some((m) => m.type === 'audio_turn' && m.phase === 'end')""")
    turn = str(app.page.evaluate("() => [...audioTurnOutbox.keys()][0]"))
    app.page.evaluate("""(turn) => {
        window.__firstPending = audioTurnOutbox.get(turn).pendingSince;
        window.__reads = 0;
        window.__activeReads = 0;
        window.__maxActiveReads = 0;
        window.__holdRead = false;
        window.__lateDetail = {turns: [], voice_intakes: [{
            turn_id: turn, session_id: 'test-session', ordinal: 1,
            status: 'processing', age_ms: 0,
        }]};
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
    }""", turn)
    app.fast_forward(31)
    app.receive({
        "type": "session", "session_id": _SESSION, "resumed": True,
        "persona": "luna", "turns": [], "voice_intakes": [{
            "turn_id": turn, "session_id": _SESSION, "ordinal": 1,
            "status": "processing", "age_ms": 0,
        }],
    })
    bubble = app.page.locator(f"[data-client-turn-id='{turn}']")
    assert bubble.get_attribute("data-voice-retryable") == "true"
    assert app.page.evaluate("""(turn) => pendingDurableAudioTurns.get(turn).pendingSince
        <= window.__firstPending""", turn)
    app.page.evaluate("""() => {
        window.__revived = false;
        new MutationObserver(() => {
            window.__revived ||= !!document.querySelector(
                '#chat [data-voice-pending], #chat [data-voice-processing]');
        }).observe(document.querySelector('#chat'), {
            subtree: true, childList: true, attributes: true,
        });
    }""")
    return turn


def _tick(app: AppHarness, count: int = 1) -> None:
    """Advance in cadence-sized steps, allowing async responses between ticks."""
    for _ in range(count):
        app.fast_forward(2.1)
        app.page.evaluate("() => Promise.resolve()")


def _reads(app: AppHarness) -> int:
    return int(app.page.evaluate("() => window.__reads"))


@pytest.mark.fake_clock
def test_words_durable_after_an_empty_resume_render_without_another_return_or_click(
    app: AppHarness,
) -> None:
    turn = _empty_resume_after_the_deadline(app)
    _tick(app)
    assert _reads(app) >= 1, "retryable acceptance stopped reconciling after empty resume"
    assert app.page.evaluate("""(turn) => pendingDurableAudioTurns.get(turn).pendingSince
        <= window.__firstPending""", turn)
    app.page.evaluate("""([turn, words]) => { window.__lateDetail.turns = [{
        id: 71, session_id: 'test-session', client_turn_id: turn,
        role: 'user', text: words, language: 'en', has_audio: true,
    }]; }""", [turn, _WORDS])
    _tick(app, 3)
    canonical = app.page.locator(f".msg.user[data-client-turn-id='{turn}'][data-turn-id='71']")
    assert canonical.count() == 1
    assert _WORDS in (canonical.text_content() or "")
    assert app.page.locator("[data-voice-retryable], [data-voice-pending]").count() == 0
    assert not app.page.evaluate("() => window.__revived")
    stopped = _reads(app)
    _tick(app, 10)
    assert _reads(app) == stopped, "canonical words did not stop status reads"


@pytest.mark.fake_clock
def test_a_same_session_transcript_repaint_keeps_reconciliation_running(app: AppHarness) -> None:
    with capture_clock_observation(app, "same_session_repaint_admission"):
        _empty_resume_after_the_deadline(app)
        _tick(app)
        before = _reads(app)
        assert before >= 1
        app.page.evaluate("""() => {
            resetTranscript(true);
            setOpenSession('test-session');
            reconcileDurableVoiceIntakeHistory(window.__lateDetail.voice_intakes);
        }""")
        _tick(app, 2)
        assert _reads(app) > before, "a same-session repaint stopped late-word recovery"
        assert not app.page.evaluate("() => window.__revived")


@pytest.mark.fake_clock
def test_background_reads_keep_one_retry_button(app: AppHarness) -> None:
    """A read that changes nothing must not repaint: live regions re-announce, focus drops."""
    turn = _empty_resume_after_the_deadline(app)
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
    _tick(app, 10)
    assert _reads(app) >= 5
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
    turn = _empty_resume_after_the_deadline(app)
    _tick(app)
    before = _reads(app)
    assert before >= 1
    app.page.evaluate("() => resetTranscript()")
    _tick(app, 2)
    assert _reads(app) == before, "the search kept reading while the conversation was closed"
    app.page.evaluate("""() => {
        setOpenSession('test-session');
        reconcileDurableVoiceIntakeHistory(window.__lateDetail.voice_intakes);
    }""")
    _tick(app, 2)
    assert _reads(app) > before, "leaving and returning stopped late-word recovery"
    assert app.page.evaluate("""(turn) => {
        const bubbles = document.querySelectorAll(`#chat [data-client-turn-id='${turn}']`);
        return bubbles.length === 1 && bubbles[0].dataset.voiceRetryable === 'true'
            && bubbles[0].querySelectorAll('button').length === 1;
    }""", turn), "the reopened conversation does not show one retryable bubble with one button"
    assert not app.page.evaluate("() => window.__revived")


@pytest.mark.fake_clock
def test_a_session_change_stops_background_reads(app: AppHarness) -> None:
    _empty_resume_after_the_deadline(app)
    _tick(app)
    assert _reads(app) >= 1
    app.page.evaluate("() => setOpenSession('a-different-session')")
    stopped = _reads(app)
    _tick(app, 10)
    assert _reads(app) == stopped


@pytest.mark.fake_clock
@pytest.mark.parametrize("status", ["completed", "unheard", "failed", "audio_failed"])
def test_a_terminal_intake_stops_background_reads(app: AppHarness, status: str) -> None:
    turn = _empty_resume_after_the_deadline(app)
    app.page.evaluate("(status) => { window.__lateDetail.voice_intakes[0].status = status; }", status)
    _tick(app, 2)
    assert _reads(app) >= 1
    assert app.page.evaluate("""(turn) => !pendingDurableAudioTurns.has(turn)
        || !!pendingDurableAudioTurns.get(turn).status""", turn)
    stopped = _reads(app)
    _tick(app, 10)
    assert _reads(app) == stopped
    assert not app.page.evaluate("() => window.__revived")


@pytest.mark.fake_clock
def test_hung_status_reads_are_deduplicated_and_stale_words_cannot_change_session(
    app: AppHarness,
) -> None:
    turn = _empty_resume_after_the_deadline(app)
    app.page.evaluate("() => { window.__holdRead = true; }")
    _tick(app)
    assert _reads(app) == 1
    app.page.evaluate("""(turn) => {
        void refreshDurableVoiceStatus(turn);
        void refreshDurableVoiceStatus(turn, {requested: true});
    }""", turn)
    assert _reads(app) == 1, "overlapping status reads were not coalesced"
    _tick(app, 4)
    assert _reads(app) >= 2, "a timed-out read permanently stopped recovery"
    assert app.page.evaluate("() => window.__maxActiveReads") == 1
    app.page.evaluate("""([turn, words]) => {
        setOpenSession('a-different-session');
        window.__resolveStatus({turns: [{id: 71, session_id: 'test-session',
            client_turn_id: turn, role: 'user', text: words}], voice_intakes: []});
    }""", [turn, _WORDS])
    stopped = _reads(app)
    _tick(app, 10)
    assert _reads(app) == stopped
    assert app.page.get_by_text(_WORDS).count() == 0


_STOPS_ANSWERING = {
    # A status read that fails outright.
    "error": "api = async () => { window.__reads++; throw new Error('unreachable'); };",
    # A reply that no longer says the turn is being worked on, and has no words.
    "unreported": "window.__lateDetail = {turns: [], voice_intakes: []};",
}


def _age_s(app: AppHarness, turn: str) -> float:
    """Seconds since the turn's first render, on the page's own clock."""
    return float(app.page.evaluate(
        "(turn) => pendingAgeMs(pendingDurableAudioTurns.get(turn).pendingSince) / 1000", turn,
    ))


@pytest.mark.fake_clock
def test_words_filed_past_the_horizon_are_drawn_while_the_server_still_reports_processing(
    app: AppHarness,
) -> None:
    """The horizon is not an age limit on a turn the server says it is working on.

    Window: the page's clock from the empty resume (31 s after first render) to
    the words' arrival past 200 s, every status reply reporting `processing`.
    Reddening value: `drawn` 0 (the search ended at 120 s, as at e481663).
    """
    turn = _empty_resume_after_the_deadline(app)
    _tick(app, 45)
    at_the_horizon = _reads(app)
    _tick(app, 36)
    age = _age_s(app, turn)
    assert age >= 200, f"the words must arrive past 200 s; the turn is {age} s old"
    past_the_horizon = _reads(app) - at_the_horizon
    app.page.evaluate("""([turn, words]) => { window.__lateDetail.turns = [{
        id: 71, session_id: 'test-session', client_turn_id: turn,
        role: 'user', text: words, language: 'en', has_audio: true,
    }]; }""", [turn, _WORDS])
    _tick(app, 3)
    canonical = app.page.locator(f".msg.user[data-client-turn-id='{turn}'][data-turn-id='71']")
    drawn = canonical.count()
    assert drawn == 1, (
        f"words filed {age} s after the first render were never drawn: drawn={drawn}, "
        f"status reads past the horizon={past_the_horizon}"
    )
    assert _WORDS in (canonical.text_content() or "")
    assert app.page.locator("[data-voice-retryable], [data-voice-pending]").count() == 0
    assert not app.page.evaluate("() => window.__revived")
    stopped = _reads(app)
    _tick(app, 10)
    assert _reads(app) == stopped, "canonical words did not stop status reads"


@pytest.mark.fake_clock
@pytest.mark.parametrize("silence", sorted(_STOPS_ANSWERING))
def test_recovery_reads_end_at_the_horizon_once_the_server_stops_answering(
    app: AppHarness, silence: str,
) -> None:
    """Without the server's word that the turn is being worked on, the search is bounded."""
    turn = _empty_resume_after_the_deadline(app)
    app.page.evaluate(f"() => {{ {_STOPS_ANSWERING[silence]} }}")
    _tick(app, 45)
    stopped = _reads(app)
    assert 35 <= stopped <= 45, "background reads need both progress and a bounded cadence"
    assert app.page.evaluate("""(turn) => pendingDurableAudioTurns.get(turn).pendingSince
        <= window.__firstPending""", turn)
    _tick(app, 60)
    assert _reads(app) == stopped, "an unanswering server renewed the recovery horizon"
    assert not app.page.evaluate("() => window.__revived")


@pytest.mark.fake_clock
def test_a_server_that_stops_answering_mid_work_ends_the_search_one_horizon_later(
    app: AppHarness,
) -> None:
    """The last `processing` reply buys one horizon, not an unbounded search.

    Window: `processing` replies to about 157 s, then failing reads. Reddening
    values: fewer than 40 reads in the 105 s after the last reply (the search
    ended early), or any read more than one horizon (58 reads) after it.
    """
    turn = _empty_resume_after_the_deadline(app)
    _tick(app, 60)
    assert _age_s(app, turn) > 150
    answered = _reads(app)
    assert answered >= 50, f"only {answered} status reads while the server reported processing"
    app.page.evaluate(f"() => {{ {_STOPS_ANSWERING['error']} }}")
    _tick(app, 50)
    unanswered = _reads(app) - answered
    assert unanswered >= 40, f"the search ended early: {unanswered} reads after the last reply"
    _tick(app, 10)
    stopped = _reads(app)
    assert stopped - answered <= 58, (
        f"{stopped - answered} reads after the last reply: more than one horizon's worth"
    )
    _tick(app, 30)
    assert _reads(app) == stopped, "an unanswering server renewed the recovery horizon"
    assert not app.page.evaluate("() => window.__revived")


def _return_long_after(app: AppHarness, turn: str) -> int:
    """Leave before any read, come back 150 s after the first render; reads so far."""
    app.page.evaluate("() => resetTranscript()")
    _tick(app, 57)
    assert _reads(app) == 0, "the closed conversation was read"
    app.page.evaluate("""() => {
        setOpenSession('test-session');
        reconcileDurableVoiceIntakeHistory([{
            turn_id: window.__lateDetail.voice_intakes[0].turn_id,
            session_id: 'test-session', ordinal: 1, status: 'processing', age_ms: 0,
        }]);
    }""")
    age = _age_s(app, turn)
    assert 150 <= age < 160, f"the return must come about 150 s in; the turn is {age} s old"
    return _reads(app)


@pytest.mark.fake_clock
def test_a_return_past_the_horizon_still_reads_for_words_the_server_is_working_on(
    app: AppHarness,
) -> None:
    """The page reads while the server works, however late it came back.

    Window: I leave at 31 s, before any read, and return 150 s after the first
    render, past the 120 s horizon, to history that says `processing`; every status
    reply says so too, and the words are filed past 200 s. Reddening values: no
    read after the return (before this: 0, the search already over by age), or
    `drawn` 0. Mutation: history owes no read.
    """
    turn = _empty_resume_after_the_deadline(app)
    before = _return_long_after(app, turn)
    _tick(app, 24)
    after_the_return = _reads(app) - before
    age = _age_s(app, turn)
    assert age >= 200, f"the words must arrive past 200 s; the turn is {age} s old"
    app.page.evaluate("""([turn, words]) => { window.__lateDetail.turns = [{
        id: 71, session_id: 'test-session', client_turn_id: turn,
        role: 'user', text: words, language: 'en', has_audio: true,
    }]; }""", [turn, _WORDS])
    _tick(app, 3)
    canonical = app.page.locator(f".msg.user[data-client-turn-id='{turn}'][data-turn-id='71']")
    drawn = canonical.count()
    assert after_the_return >= 15, f"{after_the_return} status reads after a return at 150 s"
    assert drawn == 1, (
        f"words filed {age} s in were never drawn after a return at 150 s: drawn={drawn}, "
        f"reads after the return={after_the_return}"
    )
    assert _WORDS in (canonical.text_content() or "")
    assert app.page.locator("[data-voice-retryable], [data-voice-pending]").count() == 0


@pytest.mark.fake_clock
def test_a_return_past_the_horizon_to_a_server_that_does_not_answer_reads_once(
    app: AppHarness,
) -> None:
    """History owes one read, not a search: unanswered, it is the last.

    Reddening values: no read after the return, or more than one (a horizon that
    history alone restarted).
    """
    turn = _empty_resume_after_the_deadline(app)
    app.page.evaluate(f"() => {{ {_STOPS_ANSWERING['error']} }}")
    before = _return_long_after(app, turn)
    _tick(app, 30)
    assert _reads(app) - before == 1, f"{_reads(app) - before} reads after the return"
    assert app.page.evaluate("""(turn) => {
        const bubbles = document.querySelectorAll(`#chat [data-client-turn-id='${turn}']`);
        return bubbles.length === 1 && bubbles[0].dataset.voiceRetryable === 'true'
            && bubbles[0].querySelectorAll('button').length === 1;
    }""", turn), "the returned conversation does not show one retryable bubble"
