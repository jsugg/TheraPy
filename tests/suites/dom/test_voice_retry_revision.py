"""A Retry can only act on the current durable revision of the recording."""

import pytest
from playwright.sync_api import Route, expect

from tests.suites.dom.harness import ORIGIN, AppHarness, wait_for_client


@pytest.mark.fake_clock
def test_a_late_failed_snapshot_cannot_restore_retry_after_completion(app: AppHarness) -> None:
    app.page.evaluate("""() => {
        setOpenSession('test-session');
        const failed = {turn_id: 'recording', session_id: 'test-session',
            status: 'failed', revision: 4, retryable: true, ordinal: 1};
        reconcileDurableVoiceIntakeHistory([failed]);
        reconcileDurableVoiceIntakeHistory([{...failed, status: 'completed', revision: 6,
            retryable: false}]);
        reconcileDurableVoiceIntakeHistory([failed]);
    }""")
    assert app.page.locator('[data-voice-recovery="recording"]').count() == 0


@pytest.mark.fake_clock
@pytest.mark.parametrize("read_fails_first", [False, True])
def test_retry_conflict_reads_current_completion_instead_of_reposting(
    app: AppHarness, read_fails_first: bool,
) -> None:
    app.page.evaluate("""(readFailsFirst) => {
        setOpenSession('test-session');
        window.__retryCalls = [];
        let failRead = readFailsFirst;
        const common = {turn_id: 'recording', session_id: 'test-session', ordinal: 1};
        api = async (_path, options) => {
            if (options?.method === 'POST') {
                window.__retryCalls.push('post');
                throw Object.assign(new Error('wrong revision'), {status: 409});
            }
            window.__retryCalls.push('read');
            if (failRead) {
                failRead = false;
                throw new Error('read was unavailable');
            }
            return {
                voice_intakes: [{...common, status: 'completed', revision: 6}],
                turns: [{id: 17, role: 'user', text: 'My recording was heard',
                    language: 'en', client_turn_id: 'recording', session_id: 'test-session'}],
            };
        };
        reconcileDurableVoiceIntakeHistory([{...common, status: 'failed', revision: 4,
            retryable: true}]);
    }""", read_fails_first)
    note = app.page.locator('[data-voice-recovery="recording"]')
    note.locator("button").evaluate("button => button.click()")
    if read_fails_first:
        assert note.locator("button").is_enabled()
        note.locator("button").evaluate("button => button.click()")
    assert app.page.evaluate("() => window.__retryCalls") == (
        ["post", "read", "read"] if read_fails_first else ["post", "read"]
    )
    assert note.count() == 0
    assert app.page.get_by_text("My recording was heard", exact=True).count() == 1


@pytest.mark.parametrize("presentation", ["redraw", "already-drawn", "note-absent"])
def test_landed_retry_reconciles_another_view_before_older_failed_history(
    app: AppHarness, presentation: str,
) -> None:
    session, recording, other = "test-session", "recording", "other-session"
    path = f"/api/sessions/{session}"
    landing_id = "boot:worker:7:1"
    common = {"session_id": session, "turn_id": recording, "ordinal": 1}
    failed = {**common, "status": "failed", "retryable": True, "revision": 4}
    old: dict[str, object] = {"session": {"id": session}, "turns": [], "voice_intakes": [failed]}
    unrelated = {"session_id": session, "turn_id": "still-owed", "ordinal": 2}
    foreign = {"session_id": other, "turn_id": "foreign", "ordinal": 1}
    foreign_note = '[data-voice-recovery="foreign"]'
    live_note = app.page.locator('[data-voice-recovery="recording"]')
    user = {
        "id": 17, "session_id": session, "role": "user", "text": "My recording was heard",
        "language": "en", "client_turn_id": recording,
    }
    reply = {
        "id": 41, "session_id": session, "role": "assistant", "text": "Here is my answer.",
        "language": "en", "has_audio": True, "modality": "voice",
    }
    app.api[path] = old
    app.api["/api/offer"] = {**app.api["/api/offer"], "voice_intakes": [failed]}
    app.start_conversation()
    app.await_connection_attempt()
    app.open_channel()
    expect(live_note).to_have_count(1)
    app.page.evaluate("""([foreign, unrelated]) => {
        setOpenSession(foreign.session_id);
        reconcileDurableVoiceIntakeHistory([{...foreign, status: 'failed', revision: 4,
            retryable: true}]);
        setOpenSession(unrelated.session_id);
        reconcileDurableVoiceIntakeHistory([{...unrelated, status: 'failed', revision: 4,
            retryable: true}]);
        const handle = showLanding;
        showLanding = (...args) => {
            window.__landingFinished = handle(...args);
            return window.__landingFinished;
        };
    }""", [foreign, unrelated])
    if presentation != "redraw":
        app.receive({**reply, "type": "transcript"})
        expect(app.page.locator('[data-turn-id="41"]')).to_have_count(1)
    if presentation == "note-absent":
        live_note.evaluate("note => note.remove()")

    # Park an HTTP snapshot from before the retry and pass it through the normal
    # reconnect history merge only after the newer landing has been handled.
    held: list[Route] = []
    landing_reads: list[str] = []
    current: dict[str, object] = old

    def observer_detail(route: Route) -> None:
        if not held:
            held.append(route)
        else:
            landing_reads.append(route.request.url)
            route.fulfill(json=current)

    app.page.route(f"**{path}", observer_detail)
    with app.page.expect_request(f"**{path}"):
        app.page.evaluate("""(path) => {
            window.__olderHistory = api(path).then((detail) => renderHistoryOnce(
                detail.session.id, detail.turns, true, null, detail.voice_intakes,
            ));
        }""", path)

    # A separate renderer actually clicks Retry and gets the acknowledgement.
    posts: list[object] = []
    retry_view = app.page.context.new_page()
    try:
        def retry_post(route: Route) -> None:
            posts.append(route.request.post_data_json)
            route.fulfill(status=202, json={"status": "queued"})

        retry_view.route(f"**{path}/voice-retry", retry_post)
        retry_view.goto(ORIGIN)
        wait_for_client(retry_view)
        retry_view.evaluate("(session) => readConversation(session)", session)
        with retry_view.expect_response(f"**{path}/voice-retry"):
            retry_view.locator('[data-voice-recovery="recording"] button').click()
        assert posts == [{"turn_id": recording, "revision": 4}]
    finally:
        retry_view.close()
    current = {
        "session": {"id": session},
        "turns": [user, reply],
        "voice_intakes": [
            {**common, "status": "completed", "revision": 6},
            {**unrelated, "status": "completed", "revision": 6},
            {**foreign, "status": "completed", "revision": 6},
        ],
    }
    app.page.bring_to_front()
    with app.page.expect_console_message(lambda message: message.text == f"[landing] {landing_id} shown"):
        app.receive({
            "type": "answer_landed", "landing_id": landing_id, "session_id": session,
            "client_turn_ids": [recording, "foreign"], "assistant_turn_ids": [reply["id"]],
        })
    app.page.evaluate("() => window.__landingFinished")
    assert app.page.locator('[data-turn-id="41"]').count() == 1
    assert app.page.locator('[data-voice-recovery="still-owed"]').count() == 1, (
        "the landing removed an unrelated Retry in the same session"
    )
    assert app.page.locator(foreign_note).count() == 1, "the landing removed another session's Retry"
    assert len(held) == 1, "the old HTTP response was not parked"
    held[0].fulfill(json=old)
    app.page.evaluate("() => window.__olderHistory")
    assert live_note.count() == 0, "the landed completion did not disarm stale Retry"
    assert app.page.evaluate(
        "(turn) => voiceIntakeRevisionByTurn.get(turn)", recording,
    ) == 6, "the delayed snapshot rolled back the landing's revision"
    assert len(landing_reads) == 1, "the landing never requested its durable state"


def test_drawn_landing_acks_while_completion_read_is_parked_then_fences_it(app: AppHarness) -> None:
    session, turn_id = "test-session", "recording"
    path = f"/api/sessions/{session}"
    failed = {
        "session_id": session, "turn_id": turn_id, "status": "failed",
        "revision": 4, "retryable": True, "ordinal": 1,
    }
    reply = {
        "id": 41, "session_id": session, "role": "assistant", "text": "Here is my answer.",
        "language": "en", "has_audio": True, "modality": "voice",
    }
    app.api["/api/offer"] = {**app.api["/api/offer"], "voice_intakes": [failed]}
    app.start_conversation()
    app.await_connection_attempt()
    app.open_channel()
    app.receive({**reply, "type": "transcript"})
    expect(app.page.locator('[data-turn-id="41"]')).to_have_count(1)
    app.page.evaluate("""() => {
        const handle = showLanding;
        showLanding = (...args) => {
            window.__landingFinished = handle(...args);
            return window.__landingFinished;
        };
    }""")
    reads: list[Route] = []

    def hold(route: Route) -> None:
        reads.append(route)

    app.page.route(f"**{path}", hold)
    landing_id = "boot:worker:9:1"
    with app.page.expect_request(f"**{path}"):
        app.receive({
            "type": "answer_landed", "landing_id": landing_id, "session_id": session,
            "client_turn_ids": [turn_id], "assistant_turn_ids": [reply["id"]],
        })
    assert {"type": "answer_shown", "landing_id": landing_id} in app.sent(), (
        "the already-drawn answer waited for the completion read before acknowledging"
    )
    assert len(reads) == 1, "read was not held after the ack"

    # Reopening the same session replaces the view even when its ID is unchanged.
    app.page.evaluate("""(failed) => {
        resetTranscript();
        setOpenSession(failed.session_id);
        reconcileDurableVoiceIntakeHistory([failed]);
    }""", failed)
    reads[0].fulfill(json={
        "session": {"id": session}, "turns": [reply],
        "voice_intakes": [{**failed, "status": "completed", "revision": 6, "retryable": False}],
    })
    app.page.evaluate("() => window.__landingFinished")
    assert app.page.locator('[data-turn-id="41"]').count() == 0, "the former view repainted"
    assert app.page.locator('[data-voice-recovery="recording"] button').count() == 1
    assert app.page.evaluate("(id) => voiceIntakeRevisionByTurn.get(id)", turn_id) == 4
