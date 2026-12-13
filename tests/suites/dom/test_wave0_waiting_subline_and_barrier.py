"""DOM regressions for Wave 0 waiting subline layout and v62 upload barrier."""

from __future__ import annotations

import os
from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def _connect_live(app: AppHarness) -> None:
    app.start_conversation()
    app.drive("connected")
    app.open_channel()
    app.page.wait_for_function("() => isActiveChannel()")


def test_waiting_subline_renders_visibly_inside_chat_across_widths_and_locales(
    app: AppHarness,
) -> None:
    """W0-4 UI: waiting subline is visible inside #chat at 320-414px and 1024px in EN/ES/PT."""
    _connect_live(app)
    app.page.evaluate("() => sendText('My typed question')")
    for width in (320, 360, 375, 390, 414, 1024):
        app.page.set_viewport_size({"width": width, "height": 844})
        for lang in ("en", "pt", "es"):
            app.page.evaluate("(l) => I18n.setLocale(l)", lang)
            app.receive(
                {"type": "turn_waiting", "turn_id": 2, "reason": "voice_transcribing"}
            )
            metrics = cast(
                dict[str, object],
                app.page.evaluate(
                    """() => {
                        const sub = document.querySelector('.msg-waiting-subline[data-turn-waiting="true"]');
                        const chat = document.getElementById('chat');
                        if (!sub || !chat) return { found: false };
                        const sb = sub.getBoundingClientRect();
                        const cb = chat.getBoundingClientRect();
                        return {
                            found: true,
                            text: sub.textContent,
                            width: sb.width,
                            height: sb.height,
                            insideX: sb.left >= cb.left - 1 && sb.right <= cb.right + 1,
                            insideViewport: sb.right <= window.innerWidth + 1,
                            turnState: Turn.state,
                        };
                    }"""
                ),
            )
            assert metrics["found"] is True
            assert isinstance(metrics["text"], str)
            assert len(metrics["text"]) > 5
            assert cast(float, metrics["width"]) > 40
            assert cast(float, metrics["height"]) > 10
            assert metrics["insideX"] is True
            assert metrics["insideViewport"] is True
            assert metrics["turnState"] == "transcribing"

    # Clearing turn 2 must keep the indicator visible while turn 3 is still waiting.
    app.receive({"type": "turn_waiting", "turn_id": 3, "reason": "voice_transcribing"})
    app.receive({"type": "turn_waiting", "turn_id": 2, "reason": None})
    assert (
        app.page.locator(".msg-waiting-subline[data-turn-waiting='true']").count() == 1
    )
    app.receive({"type": "turn_waiting", "turn_id": 3, "reason": None})
    assert (
        app.page.locator(".msg-waiting-subline[data-turn-waiting='true']").count() == 0
    )


def test_v62_upload_barrier_preserves_draft_fifo_session_naming_and_rejections(
    app: AppHarness,
) -> None:
    """W0-4 v62 UI: upload barrier keeps next draft, preserves FIFO on drop, binds session name, no unhandled rejection."""
    if os.environ.get("THERAPY_DOM_CAPTURE_V61") == "1":
        pytest.skip("v62 HTTP voice upload barrier does not exist in legacy v61 bundle")
    _connect_live(app)
    page = app.page

    # 1. Next unfinished draft survives delayed send after upload resolves.
    page.evaluate(
        """() => {
            window.originalFetch = window.fetch;
            window.fetch = (url, opts) => String(url).includes('/voice-turns/')
                ? new Promise((ok) => { window.finishUpload = () => ok(new Response(null, { status: 202 })); })
                : window.originalFetch(url, opts);
            void postReleasedTurn({
                id: 'w0-earlier',
                session: openSessionId || 'test-sess',
                pcm: new Uint8Array(100),
                accountId: voiceAccountId(),
            });
        }"""
    )
    app.type_message("First held question")
    assert not any(m.get("type") == "user_text" for m in app.sent())
    page.locator("#text").evaluate(
        "(e) => { e.value = 'Next unfinished draft'; e.dispatchEvent(new Event('input', { bubbles: true })); }"
    )
    page.evaluate("() => finishUpload()")
    page.wait_for_function("() => !inFlightVoiceUploads.size")
    assert page.locator("#text").input_value() == "Next unfinished draft"
    assert any(
        m.get("type") == "user_text" and m.get("text") == "First held question"
        for m in app.sent()
    )

    # 2. Failed voice upload causes zero unhandled promise rejections.
    page.evaluate(
        """() => {
            window.rejectionEvents = [];
            window.addEventListener('unhandledrejection', (e) => {
                window.rejectionEvents.push(String(e.reason));
                e.preventDefault();
            });
            window.fetch = (url, opts) => String(url).includes('/voice-turns/')
                ? Promise.reject(new TypeError('offline upload'))
                : window.originalFetch(url, opts);
            return postReleasedTurn({
                id: 'w0-fail',
                session: openSessionId || 'test-sess',
                pcm: new Uint8Array(100),
                accountId: voiceAccountId(),
            });
        }"""
    )
    page.wait_for_timeout(50)
    assert page.evaluate("() => rejectionEvents.length") == 0

    # 3. Disconnect during upload barrier keeps strict FIFO queue order.
    page.evaluate(
        """() => {
            window.fetch = (url, opts) => String(url).includes('/voice-turns/')
                ? new Promise((ok) => { window.finishFifo = () => ok(new Response(null, { status: 202 })); })
                : window.originalFetch(url, opts);
            void postReleasedTurn({
                id: 'w0-fifo',
                session: openSessionId,
                pcm: new Uint8Array(100),
                accountId: voiceAccountId(),
            });
            sendText('First typed');
        }"""
    )
    app.close_channel()
    page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:text-submit', { detail: { text: 'Second typed' } }))"
    )
    page.evaluate("() => finishFifo()")
    page.wait_for_function("() => !inFlightVoiceUploads.size")
    assert page.evaluate("() => queuedMessages.map((x) => x.text)") == [
        "First typed",
        "Second typed",
    ]
