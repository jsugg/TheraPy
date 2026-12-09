"""The early voice notice must not advance recovery decisions."""

import pytest

from tests.suites.dom.harness import CAPTURE_KINDS, AppHarness, use_capture_kind
from tests.suites.dom.test_voice_turn_terminal_disposition import (
    VOICE_MESSAGE_NOT_ANSWERED,
    VOICE_MESSAGE_STILL_PROCESSING,
    _capture_turn,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]


@pytest.mark.parametrize("producer", CAPTURE_KINDS)
@pytest.mark.parametrize("status", ["processing", "failed", "audio_failed", "read_failed"])
def test_six_second_notice_never_advances_failure(
    app: AppHarness, producer: str, status: str
) -> None:
    use_capture_kind(app, producer)
    retry_label: str = app.page.evaluate("() => I18n.t('tryAgainNow')")
    turn = _capture_turn(app)
    detail = "/api/sessions/test-session"
    reads: list[str] = []
    app.page.on(
        "request",
        lambda request: (
            reads.append(request.url) if request.url.endswith(detail) else None
        ),
    )
    app.api[detail] = {
        "id": "test-session",
        "turns": [],
        "voice_intakes": [
            {
                "turn_id": turn,
                "session_id": "test-session",
                "ordinal": 1,
                "status": status if status in {"failed", "audio_failed"} else "processing",
                "retryable": status in {"failed", "audio_failed"},
                "revision": 1,
            }
        ],
    }
    if status == "read_failed":
        app.break_endpoint(detail)
    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn,
            "session_id": "test-session",
            "status": "accepted",
            "acceptance": "durable_audio",
        }
    )
    age = app.page.evaluate(
        "id => pendingAgeMs(pendingDurableAudioTurns.get(id).pendingSince)", turn
    )
    app.fast_forward(max(0, 5900 - age) / 1000)
    assert reads == []
    app.fast_forward(0.2)
    app.page.wait_for_function(
        "() => [...document.querySelectorAll('.msg')].some(n => n.textContent.includes('safely received and still processing'))"
    )
    assert len(reads) == 1
    assert app.page.locator('[data-voice-retryable="true"]').count() == 0
    assert app.page.get_by_role("button", name=retry_label, exact=True).count() == 0
    assert (
        app.page.locator(".msg", has_text=VOICE_MESSAGE_STILL_PROCESSING).count() == 1
    )
    app.fast_forward(18.7)
    assert app.page.locator('[data-voice-retryable="true"]').count() == 0
    app.fast_forward(0.3)
    if status in {"failed", "audio_failed"}:
        app.page.wait_for_function(
            'id => Boolean(document.querySelector(`[data-voice-recovery="${CSS.escape(id)}"]`))',
            arg=turn,
        )
        recovery = app.page.locator(f'[data-voice-recovery="{turn}"]')
        assert recovery.count() == 1
        assert recovery.get_by_role("button", name=retry_label, exact=True).is_enabled()
    else:
        app.page.wait_for_function(
            "() => Boolean(document.querySelector('[data-voice-retryable=true]'))",
        )
        error = app.page.locator(".msg", has_text=VOICE_MESSAGE_NOT_ANSWERED)
        assert error.count() == 1
        assert error.get_attribute("data-voice-retryable") == "true"
    assert len(reads) == 2


@pytest.mark.parametrize("producer", CAPTURE_KINDS)
def test_typed_reply_has_no_six_second_voice_notice(app: AppHarness, producer: str) -> None:
    use_capture_kind(app, producer)
    retry_label: str = app.page.evaluate("() => I18n.t('tryAgainNow')")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:text-submit", {
            detail: { text: "A typed question for you." },
        }))""",
    )
    assert any(message.get("type") == "user_text" for message in app.sent())
    reads: list[str] = []
    app.page.on("request", lambda request: reads.append(request.url))
    app.fast_forward(6.1)
    assert not any("/api/sessions/" in url for url in reads)
    assert app.page.locator(".msg", has_text=VOICE_MESSAGE_STILL_PROCESSING).count() == 0
    assert app.page.get_by_role("button", name=retry_label, exact=True).count() == 0


@pytest.mark.parametrize("producer", CAPTURE_KINDS)
def test_voice_notice_waits_for_reply_after_transcription(
    app: AppHarness, producer: str
) -> None:
    use_capture_kind(app, producer)
    turn = _capture_turn(app)
    detail = "/api/sessions/test-session"
    app.api[detail] = {"id": "test-session", "turns": [], "voice_intakes": []}
    reads: list[str] = []
    app.page.on(
        "request",
        lambda req: reads.append(req.method) if req.url.endswith(detail) else None,
    )
    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn,
            "session_id": "test-session",
            "status": "accepted",
            "acceptance": "durable_audio",
        }
    )
    age: float = app.page.evaluate(
        "id => pendingAgeMs(pendingDurableAudioTurns.get(id).pendingSince)", turn
    )
    app.fast_forward(1)
    app.receive(
        {
            "type": "transcript",
            "role": "user",
            "id": 10,
            "turn_id": turn,
            "session_id": "test-session",
            "text": "My recognized voice message.",
            "language": "en",
        }
    )
    bubble = app.page.locator(f'.msg.user[data-client-turn-id="{turn}"]')
    assert bubble.get_by_text("My recognized voice message.", exact=True).is_visible()
    app.fast_forward(max(0, 5.8 - age / 1000 - 1))
    assert reads == []
    assert bubble.get_by_text(VOICE_MESSAGE_STILL_PROCESSING, exact=True).count() == 0
    app.fast_forward(0.4)
    notice = bubble.get_by_text(VOICE_MESSAGE_STILL_PROCESSING, exact=True)
    notice.wait_for(timeout=3000)
    assert reads == ["GET"]
    assert bubble.get_by_text("My recognized voice message.", exact=False).is_visible()
    assert notice.count() == 1
    app.receive(
        {
            "type": "transcript",
            "role": "assistant",
            "id": 11,
            "session_id": "test-session",
            "text": "An unrelated reply.",
            "language": "en",
            "reply_to_voice_turn_ids": ["another-turn"],
        }
    )
    assert notice.count() == 1
    app.receive(
        {
            "type": "transcript",
            "role": "assistant",
            "id": 12,
            "session_id": "test-session",
            "text": "This is your answer.",
            "language": "en",
            "reply_to_voice_turn_ids": [turn],
        }
    )
    assert app.page.get_by_text("This is your answer.", exact=True).is_visible()
    assert notice.count() == 0
    app.fast_forward(25)
    assert reads == ["GET"]


@pytest.mark.parametrize("producer", CAPTURE_KINDS)
def test_late_outbox_restoration_rebases_all_voice_timers(
    app: AppHarness, producer: str
) -> None:
    use_capture_kind(app, producer)
    turn = _capture_turn(app)
    detail = "/api/sessions/test-session"
    app.hang(detail)
    reads: list[str] = []
    app.page.on(
        "request",
        lambda req: reads.append(req.method) if req.url.endswith(detail) else None,
    )
    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn,
            "session_id": "test-session",
            "status": "accepted",
            "acceptance": "durable_audio",
        }
    )
    # Supply the first-render timestamp at the point where late IndexedDB
    # adoption hands it to the clock rebasing code.
    app.page.evaluate(
        """id => {
        // Keep the status read outstanding past the independent 30 s deadline.
        const sleep = window.setTimeout;
        window.setTimeout = (callback, delay, ...args) =>
            sleep(callback, delay === DURABLE_VOICE_STATUS_TIMEOUT_MS ? 10000 : delay, ...args);
        acceptedAudioTurnFirstRenders.set(id, Date.now() - 8000);
        applyKeptAudioTurnFirstRenders();
    }""",
        turn,
    )
    app.fast_forward(0.1)
    app.page.get_by_text(VOICE_MESSAGE_STILL_PROCESSING, exact=True).wait_for(
        timeout=3000
    )
    assert reads == ["GET"]
    assert app.page.locator('[data-voice-retryable="true"]').count() == 0
    app.fast_forward(16.7)
    assert reads == ["GET"]
    with app.page.expect_request(lambda req: req.url.endswith(detail), timeout=3000) as recheck:
        app.fast_forward(0.4)
    assert recheck.value.method == "GET"
    assert reads == ["GET", "GET"]
    assert app.page.locator('[data-voice-retryable="true"]').count() == 0
    app.fast_forward(4.6)
    assert app.page.locator('[data-voice-retryable="true"]').count() == 0
    app.fast_forward(0.4)
    app.page.get_by_text(VOICE_MESSAGE_NOT_ANSWERED, exact=False).wait_for(timeout=3000)
    assert app.page.locator('[data-voice-retryable="true"]').count() == 1


@pytest.mark.parametrize("producer", CAPTURE_KINDS)
def test_returning_to_unanswered_voice_turn_keeps_one_early_status_read(
    app: AppHarness, producer: str
) -> None:
    use_capture_kind(app, producer)
    session = "voice-notice-return"
    other = "other-conversation"
    turn = _capture_turn(app, session_id=session)
    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn,
            "session_id": session,
            "status": "accepted",
            "acceptance": "durable_audio",
        }
    )
    app.reopen()

    detail = f"/api/sessions/{session}"
    app.api[detail] = {
        "session": {"id": session},
        "turns": [
            {
                "id": 47,
                "role": "user",
                "modality": "voice",
                "language": "en",
                "text": "My recognized recording.",
                "client_turn_id": turn,
            }
        ],
        "voice_intakes": [
            {
                "turn_id": turn,
                "session_id": session,
                "ordinal": 1,
                "status": "processing",
                "revision": 1,
                "age_ms": 7000,
            }
        ],
    }
    app.api[f"/api/sessions/{other}"] = {
        "session": {"id": other},
        "turns": [],
        "voice_intakes": [],
    }
    app.page.evaluate(
        """path => {
            window.noticeRequests = [];
            const fetch = window.fetch.bind(window);
            window.fetch = (input, options) => {
                if (input === path) window.noticeRequests.push(options?.method || "GET");
                return fetch(input, options);
            };
        }""",
        detail,
    )
    notice = app.page.locator(f'.msg.user[data-client-turn-id="{turn}"]').get_by_text(
        VOICE_MESSAGE_STILL_PROCESSING, exact=True
    )
    app.page.evaluate("id => readConversation(id)", session)
    notice.wait_for(timeout=3000)
    assert app.page.evaluate("window.noticeRequests") == ["GET", "GET"]

    app.page.evaluate("id => readConversation(id)", other)
    assert notice.count() == 0
    app.page.evaluate("id => readConversation(id)", session)
    notice.wait_for(timeout=3000)
    assert notice.count() == 1
    assert app.page.evaluate("window.noticeRequests") == ["GET", "GET", "GET"]
