"""Every v62 voice-turn `begin` says whether the recording it opens is still going on: `live: true`
while the owner holds it, `live: false` when, at the moment the `begin` is sent, the recording is
already finished (released or sealed). The server cuts an audible reply at any `begin` except
`live: false`, so a press still interrupts a reply and a recording sent whole does not."""

from __future__ import annotations

from typing import cast

import pytest
from playwright.sync_api import Request, Route

from tests.suites.dom.harness import PIN_WORKLET_CAPTURE, AppHarness
from tests.suites.dom.ramp_microphone import RAMP_MICROPHONE
from tests.suites.dom.test_voice_hold_survives_being_killed import (
    _restart_and_reconnect,  # pyright: ignore[reportPrivateUsage]
    _wait_for_partial,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

_HELD = "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true"


@pytest.fixture
def v62_app(request: pytest.FixtureRequest) -> AppHarness:
    app = cast("AppHarness", request.getfixturevalue("app"))
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.page.add_init_script(RAMP_MICROPHONE)
    return app


def _begins(app: AppHarness) -> list[dict[str, object]]:
    return [
        m
        for m in app.sent_on_every_peer()
        if m.get("type") == "audio_turn" and m.get("phase") == "begin"
    ]


def _press(app: AppHarness) -> None:
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
    )
    app.page.wait_for_function(_HELD, timeout=8_000)


def _speak_and_release(app: AppHarness) -> None:
    app.page.evaluate("() => { void window.__rampMic.play(8_000, 0); }")
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 8_000", timeout=8_000
    )
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled: false}}))"""
    )


def _live(app: AppHarness) -> None:
    app.reopen()
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null", timeout=8_000
    )


def test_a_press_opens_its_turn_live(v62_app: AppHarness) -> None:
    app = v62_app
    _live(app)
    _press(app)
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || []).map(JSON.parse)
            .some((m) => m.type === 'audio_turn' && m.phase === 'begin')""",
        timeout=8_000,
    )
    assert [m.get("live") for m in _begins(app)] == [True], _begins(app)
    _speak_and_release(app)


def test_a_turn_opened_after_its_release_is_not_live(v62_app: AppHarness) -> None:
    """Released before its channel could carry it (a new conversation named late by the channel):
    the begin goes out with the recording already finished."""
    app = v62_app
    app.reopen()
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": None}
    app.page.evaluate(
        """() => {
            document.getElementById("session-new").click();
            document.getElementById("mic").dispatchEvent(new PointerEvent("pointerdown", {
                pointerId: 71, isPrimary: true, pointerType: "mouse", button: 0, buttons: 1,
                clientY: 200, bubbles: true, cancelable: true}));
            void window.__rampMic.play(8_000, 0);
        }"""
    )
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 8_000 + 1_600", timeout=8_000
    )
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(new PointerEvent("pointerup", {
            pointerId: 71, isPrimary: true, pointerType: "mouse", button: 0, bubbles: true}))"""
    )
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    app.receive(
        {"type": "session", "session_id": "named-late", "turns": [], "resumed": False}
    )
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || []).map(JSON.parse)
            .some((m) => m.type === 'audio_turn' && m.phase === 'end')""",
        timeout=15_000,
    )
    assert [m.get("live") for m in _begins(app)] == [False], _begins(app)


def _drop_and_reconnect(app: AppHarness, *, release_while_down: bool) -> None:
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || []).map(JSON.parse)
            .some((m) => m.type === 'audio_turn' && m.phase === 'begin')""",
        timeout=8_000,
    )
    before = app.page.evaluate("() => window.__rtc.peers.length")
    app.page.evaluate("() => { window.__rtc.channel().__droppedByTest = true; }")
    app.close_channel()
    if release_while_down:
        _speak_and_release(app)
    app.page.evaluate(
        "() => { startConversation().catch(observeConnectionRejection); }"
    )
    app.page.evaluate("() => window.Reconnect.stop()")
    app.page.wait_for_function(
        "(n) => window.__rtc.peers.length > n", arg=before, timeout=8_000
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || []).map(JSON.parse)
            .some((m) => m.type === 'audio_turn' && m.phase === 'begin')""",
        timeout=8_000,
    )


def test_a_turn_replayed_while_still_held_stays_live(v62_app: AppHarness) -> None:
    app = v62_app
    _live(app)
    _press(app)
    _drop_and_reconnect(app, release_while_down=False)
    assert [m.get("live") for m in _begins(app)] == [True, True], _begins(app)
    _speak_and_release(app)


def test_a_turn_released_before_its_replay_is_replayed_not_live(
    v62_app: AppHarness,
) -> None:
    app = v62_app
    _live(app)
    _press(app)
    _drop_and_reconnect(app, release_while_down=True)
    assert [m.get("live") for m in _begins(app)] == [True, False], _begins(app)


def test_a_turn_released_as_its_channel_reopens_is_replayed_not_live(
    v62_app: AppHarness,
) -> None:
    """Released in the task the new channel opens: the begin goes out before the turn's cut is
    published, and still says the recording is over."""
    app = v62_app
    _live(app)
    _press(app)
    app.page.evaluate("() => { void window.__rampMic.play(8_000, 0); }")
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 8_000", timeout=8_000
    )
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || []).map(JSON.parse)
            .some((m) => m.type === 'audio_turn' && m.phase === 'begin')""",
        timeout=8_000,
    )
    before = app.page.evaluate("() => window.__rtc.peers.length")
    app.page.evaluate("() => { window.__rtc.channel().__droppedByTest = true; }")
    app.close_channel()
    app.page.evaluate(
        "() => { startConversation().catch(observeConnectionRejection); }"
    )
    app.page.evaluate("() => window.Reconnect.stop()")
    app.page.wait_for_function(
        "(n) => window.__rtc.peers.length > n", arg=before, timeout=8_000
    )
    app.await_connection_attempt()
    app.drive("connected")
    replayed = app.page.evaluate(
        """() => {
            document.dispatchEvent(new CustomEvent("therapy:voice-end", {detail: {cancelled: false}}));
            window.__rtc.openChannel();
            return (window.__rtc.channel()?.sent || []).map(JSON.parse)
                .filter((m) => m.type === 'audio_turn')
                .map((m) => ({phase: m.phase, live: m.live}));
        }"""
    )
    assert replayed == [{"phase": "begin", "live": False}], replayed


def test_a_turn_sent_before_a_reload_is_replayed_not_live(v62_app: AppHarness) -> None:
    """Sent whole but never acknowledged: after a reload the app replays it on its own."""
    app = v62_app
    _live(app)
    _press(app)
    _speak_and_release(app)
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || []).map(JSON.parse)
            .some((m) => m.type === 'audio_turn' && m.phase === 'end')""",
        timeout=8_000,
    )
    app.reopen()
    app.page.evaluate(
        "async () => { await audioTurnOutboxHydration; await captureRuntime.ready; }"
    )
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || []).map(JSON.parse)
            .some((m) => m.type === 'audio_turn' && m.phase === 'begin')""",
        timeout=8_000,
    )
    replayed = [
        m.get("live")
        for m in (
            app.page.evaluate(
                "() => (window.__rtc.channel()?.sent || []).map(JSON.parse)"
            )
        )
        if m.get("type") == "audio_turn" and m.get("phase") == "begin"
    ]
    assert replayed == [False], replayed


def test_a_hold_cut_short_by_the_page_being_killed_opens_nothing_after_the_restart(
    v62_app: AppHarness,
) -> None:
    """The owner never released it, so the restarted page lets it go: no `begin`, no post."""
    app = v62_app
    _live(app)
    _press(app)
    app.page.evaluate("() => { void window.__rampMic.play(48_000, 0); }")
    _wait_for_partial(app)
    posted: list[str] = []

    def accept(route: Route, request: Request) -> None:
        posted.append(request.url)
        route.fulfill(status=202, content_type="application/json", body="{}")

    app.page.route("**/api/sessions/*/voice-turns/*", accept)
    _restart_and_reconnect(app)
    app.page.wait_for_function(
        "async () => { await captureRecoveryStore.ready; return true; }", timeout=8_000
    )
    app.page.wait_for_function("() => captureRecoveryStore.items().length === 0", timeout=8_000)
    app.page.wait_for_timeout(1_000)
    assert _begins(app) == [], _begins(app)
    assert posted == [], posted


def test_a_partial_kept_by_an_earlier_client_and_sent_by_the_owner_is_not_live(
    v62_app: AppHarness,
) -> None:
    app = v62_app
    _live(app)
    app.page.evaluate(
        """async () => {
            const db = await audioTurnStorageDatabase;
            await new Promise((resolve, reject) => {
                const transaction = db.transaction(["partials"], "readwrite");
                transaction.objectStore("partials").put({
                    turn_id: "kept-by-v61", createdAt: Date.now(), rate: 16000,
                    session_id: "test-session", ownership_token: conversationOwnershipToken,
                    pcm: Int16Array.from({length: 1600}, (_, i) => -(i + 1))});
                transaction.oncomplete = () => resolve();
                transaction.onabort = () => reject(transaction.error);
            });
        }"""
    )
    app.reopen()
    app.page.evaluate(
        "async () => { await audioTurnOutboxHydration; await captureRuntime.ready; }"
    )
    _live(app)
    assert _send_the_draft_and_read_its_begins(app) == [
        {"turn_id": "kept-by-v61", "live": False}
    ]


def _send_the_draft_and_read_its_begins(app: AppHarness) -> list[dict[str, object]]:
    before = len(_begins(app))
    app.page.locator("[data-voice-unsent-send]").first.click()
    app.page.wait_for_function(
        "(n) => (window.__rtc.channel()?.sent || []).map(JSON.parse)"
        ".filter((m) => m.type === 'audio_turn' && m.phase === 'begin').length > n",
        arg=before,
        timeout=8_000,
    )
    sent = _begins(app)[before:]
    assert [m.get("live") for m in sent] == [False], _begins(app)
    return [{"turn_id": m["turn_id"], "live": m.get("live")} for m in sent]
