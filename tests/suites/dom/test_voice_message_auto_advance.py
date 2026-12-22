"""WhatsApp-style continuous voice-message auto-advance playback.

When the owner plays a voice message in a conversation, finishing it automatically
starts the immediately following voice message on the shared `<audio>` element —
across user and assistant turns alike — while skipping non-message UI chrome
(language dividers, merged-voice markers, waiting sublines) and stopping cleanly
at any text-only message, end of conversation, manual pause, Talk press, live
assistant speech, conversation switch/detach, or audio error.
"""

from __future__ import annotations

import wave
from collections.abc import Generator
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import pytest
from playwright.sync_api import Browser, Locator, Route, expect, sync_playwright

from tests.suites.dom.harness import AppHarness
from tests.utils import current_chrome

pytestmark = pytest.mark.dom

SESSION = "voice-chain-session"
OTHER_SESSION = "other-chain-session"
PHONE_WIDTHS = (320, 390, 414)
DESKTOP_WIDTH = 1280


@pytest.fixture(scope="module", params=["chromium", "webkit"])
def dom_browser(request: pytest.FixtureRequest) -> Generator[Browser]:
    """Run on real Chromium (strict autoplay policy) and Playwright WebKit."""
    with sync_playwright() as play:
        if request.param == "chromium":
            browser = play.chromium.launch(
                **cast(dict[str, Any], current_chrome.launch_options()),
                args=[
                    "--use-fake-device-for-media-stream",
                    "--use-fake-ui-for-media-stream",
                    "--autoplay-policy=document-user-activation-required",
                    "--disable-features=AudioServiceOutOfProcess",
                    "--disable-audio-output",
                ],
            )
            current_chrome.confirm(browser)
        else:
            if not Path(play.webkit.executable_path).is_file():
                pytest.skip("Playwright WebKit is not installed")
            browser = play.webkit.launch()
        try:
            yield browser
        finally:
            browser.close()


def _wav_bytes(seconds: float = 0.35, sample_rate: int = 8000) -> bytes:
    frames = max(1, int(round(seconds * sample_rate)))
    buf = BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        pattern = b"\x00\x20\x00\xe0"
        raw = (pattern * ((frames // 2) + 2))[: frames * 2]
        wav.writeframes(raw)
    return buf.getvalue()


def _serve_ranged(route: Route, body: bytes) -> None:
    requested = route.request.headers.get("range")
    if requested is None:
        route.fulfill(
            status=200,
            content_type="audio/wav",
            body=body,
            headers={"Accept-Ranges": "bytes", "Cache-Control": "private, no-store"},
        )
        return
    first, _, last = requested.removeprefix("bytes=").partition("-")
    start = int(first)
    end = int(last) if last else len(body) - 1
    route.fulfill(
        status=206,
        content_type="audio/wav",
        body=body[start : end + 1],
        headers={
            "Accept-Ranges": "bytes",
            "Cache-Control": "private, no-store",
            "Content-Range": f"bytes {start}-{end}/{len(body)}",
        },
    )


def _turn(
    turn_id: int,
    role: str,
    text: str,
    *,
    has_audio: bool = True,
    duration_ms: int = 350,
    language: str = "en",
    session_id: str = SESSION,
) -> dict[str, object]:
    row: dict[str, object] = {
        "id": turn_id,
        "session_id": session_id,
        "role": role,
        "modality": "voice" if has_audio else "text",
        "language": language,
        "text": text,
        "has_audio": has_audio,
    }
    if has_audio:
        row["audio_duration_ms"] = duration_ms
    return row


def _open_session(app: AppHarness, session_id: str, turns: list[dict[str, object]]) -> None:
    app.api[f"/api/sessions/{session_id}"] = {
        "session": {"id": session_id, "title": f"Session {session_id}", "persona": "luna"},
        "turns": turns,
        "voice_intakes": [],
    }
    app.page.evaluate(
        """(id) => document.dispatchEvent(
            new CustomEvent("therapy:session-open", { detail: { sessionId: id } })
        )""",
        session_id,
    )
    app.page.wait_for_function(
        """([id, expected]) => {
            const nodes = document.querySelectorAll(`#chat .msg[data-session-id="${id}"]`);
            return nodes.length === expected && !document.querySelector("#chat .transcript-loading");
        }""",
        arg=[session_id, len(turns)],
        timeout=10_000,
    )


def _route_audio(
    app: AppHarness,
    turn_durations: dict[int, float | None],
    *,
    session_id: str = SESSION,
) -> None:
    """Serve valid WAV audio for turns, or HTTP 500 when duration is None."""
    bodies = {
        tid: _wav_bytes(dur) if dur is not None else None
        for tid, dur in turn_durations.items()
    }

    def handle(route: Route) -> None:
        url = route.request.url
        for tid, body in bodies.items():
            if f"/api/sessions/{session_id}/turns/{tid}/audio" in url:
                if body is None:
                    route.fulfill(status=500, content_type="text/plain", body="broken audio")
                else:
                    _serve_ranged(route, body)
                return
        route.fulfill(status=404, content_type="text/plain", body="missing audio")

    app.page.route(f"**/api/sessions/{session_id}/turns/*/audio", handle)


def _install_playback_recorder(app: AppHarness) -> None:
    """Record every shared `<audio>` play() start and element identity without altering behavior."""
    app.page.evaluate(
        """() => {
            window.__playbackLog = [];
            window.__audioElements = new Set();
            const realPlay = HTMLMediaElement.prototype.play;
            HTMLMediaElement.prototype.play = function (...args) {
                if (this.hidden) {
                    window.__audioElements.add(this);
                    const entry = {
                        src: this.src,
                        currentTimeAtCall: this.currentTime,
                        elementCount: window.__audioElements.size,
                    };
                    window.__playbackLog.push(entry);
                }
                return realPlay.apply(this, args);
            };
        }"""
    )


def _msg(app: AppHarness, turn_id: int, session_id: str = SESSION) -> Locator:
    return app.page.locator(f'#chat .msg[data-session-id="{session_id}"][data-turn-id="{turn_id}"]')


def _expect_reset_idle(msg: Locator) -> None:
    expect(msg.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")
    expect(msg.locator(".wave-bar.played")).to_have_count(0)
    expect(msg.locator(".wave-bars")).to_have_attribute("aria-valuenow", "0")


def _played_turn_ids(app: AppHarness) -> list[int]:
    srcs = cast("list[str]", app.page.evaluate("() => window.__playbackLog.map((e) => e.src)"))
    ids: list[int] = []
    for src in srcs:
        marker = "/turns/"
        idx = src.find(marker)
        if idx >= 0:
            rest = src[idx + len(marker) :]
            tid = rest.split("/", 1)[0]
            if tid.isdigit():
                ids.append(int(tid))
    return ids


@pytest.mark.parametrize("event", [
    "therapy:covered", "therapy:account-changed", "therapy:data-reset", "pagehide",
    "therapy:session-new", "therapy:session-deleted", "therapy:session-open",
])
def test_private_playback_releases_the_previous_source(app: AppHarness, event: str) -> None:
    _route_audio(app, {1: 8, 2: 1})
    _install_playback_recorder(app)
    _open_session(app, SESSION, [_turn(1, "assistant", "Private clip", duration_ms=8000), _turn(2, "user", "Next")])
    _msg(app, 1).locator(".play-button").click()
    app.page.wait_for_function("() => [...__audioElements][0]?.currentTime > 0.05", timeout=8_000)
    app.page.evaluate("""other => document.dispatchEvent(
        new CustomEvent("therapy:session-deleted", {detail: {sessionId: other}}))""", OTHER_SESSION)
    assert app.page.evaluate("() => ![...__audioElements][0].paused")
    if event == "therapy:covered":
        _msg(app, 1).locator(".play-button").click()
        assert app.page.evaluate("() => [...__audioElements][0].paused && !![...__audioElements][0].currentSrc")
    if event == "therapy:session-open":
        _open_session(app, OTHER_SESSION, [_turn(3, "assistant", "Other", session_id=OTHER_SESSION)])
    else:
        app.page.evaluate("""([name, sessionId]) => (name === 'pagehide' ? window : document)
            .dispatchEvent(new CustomEvent(name, {detail: {sessionId}}))""", [event, SESSION])
    assert app.page.evaluate("""() => {
        const [clip] = __audioElements;
        return clip.paused && !clip.getAttribute('src') && clip.readyState === HTMLMediaElement.HAVE_NOTHING;
    }""")
    assert _played_turn_ids(app) == [1]


def test_consecutive_voice_messages_auto_advance_across_roles_and_dividers(
    app: AppHarness,
) -> None:
    """User -> assistant -> (lang divider) -> user -> assistant all auto-advance on one `<audio>`."""
    turns = [
        _turn(1, "user", "First voice note", language="en", duration_ms=350),
        _turn(2, "assistant", "First reply", language="en", duration_ms=350),
        _turn(3, "user", "Second voice note in Spanish", language="es", duration_ms=350),
        _turn(4, "assistant", "Second reply in Spanish", language="es", duration_ms=350),
    ]
    _route_audio(app, {1: 0.35, 2: 0.35, 3: 0.35, 4: 0.35})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )

    # Confirm a real language divider sits between turns 2 and 3 (must be skipped).
    expect(app.page.locator("#chat .lang-divider")).to_have_count(1)
    # Also insert a hidden merged-voice-piece marker between 1 and 2 to ensure it is skipped.
    app.page.evaluate(
        """() => {
            const first = document.querySelector('#chat .msg[data-turn-id="1"]');
            const marker = document.createElement("div");
            marker.className = "merged-voice-piece";
            marker.hidden = true;
            first.after(marker);
        }"""
    )

    # Record PresentationReceipts.audioCompleted calls so removing it fails this test.
    app.page.evaluate(
        """() => {
            window.__audioCompletedIds = [];
            const orig = window.PresentationReceipts;
            if (orig) {
                window.PresentationReceipts = Object.freeze({
                    ...orig,
                    audioCompleted(node, audio) {
                        const tid = Number(node?.dataset?.turnId || 0);
                        if (tid) window.__audioCompletedIds.push({ tid, ended: Boolean(audio?.ended) });
                        return orig.audioCompleted(node, audio);
                    },
                });
            }
        }"""
    )

    # Track active progress on every turn as it plays.
    app.page.evaluate(
        """() => {
            window.__seenPlaying = [];
            const observer = new MutationObserver(() => {
                for (const msg of document.querySelectorAll('#chat .msg[data-turn-id]')) {
                    const btn = msg.querySelector('.play-button');
                    if (btn?.getAttribute('aria-label') === 'Pause message audio') {
                        const tid = Number(msg.dataset.turnId);
                        if (window.__seenPlaying.at(-1) !== tid) window.__seenPlaying.push(tid);
                    }
                }
            });
            observer.observe(document.getElementById('chat'), {
                subtree: true, attributes: true, attributeFilter: ['aria-label'],
            });
        }"""
    )

    _msg(app, 1).locator(".play-button").click()

    # Wait until the 4th clip has played and ended cleanly.
    app.page.wait_for_function(
        """() => {
            const audio = document.querySelector('audio[hidden]');
            return window.__playbackLog.length >= 4
                && audio
                && audio.ended
                && audio.src.includes('/turns/4/audio');
        }""",
        timeout=12_000,
    )
    app.page.wait_for_timeout(150)

    assert _played_turn_ids(app) == [1, 2, 3, 4]
    assert app.page.evaluate("() => window.__seenPlaying") == [1, 2, 3, 4]

    # Single shared <audio> element reused across every clip, and every clip started at 0.
    assert app.page.evaluate("() => window.__audioElements.size") == 1
    assert app.page.locator("audio[hidden]").count() == 1
    times_at_call = cast(
        "list[float]",
        app.page.evaluate("() => window.__playbackLog.map((e) => e.currentTimeAtCall)"),
    )
    assert all(t == 0 for t in times_at_call), f"clip did not start from 0: {times_at_call}"

    # Every finished message is cleanly reset to Play + 0% waveform, and each completed clip reports audioCompleted once.
    for tid in (1, 2, 3, 4):
        _expect_reset_idle(_msg(app, tid))
    assert app.page.evaluate("() => window.__audioCompletedIds") == [
        {"tid": 1, "ended": True},
        {"tid": 2, "ended": True},
        {"tid": 3, "ended": True},
        {"tid": 4, "ended": True},
    ]


def test_auto_advance_stops_immediately_at_text_only_message(app: AppHarness) -> None:
    """voice 1 -> voice 2 -> text-only 3 -> voice 4 must play 1 then 2 and STOP (never jump to 4)."""
    turns = [
        _turn(1, "user", "Voice one", has_audio=True, duration_ms=300),
        _turn(2, "assistant", "Voice two", has_audio=True, duration_ms=300),
        _turn(3, "user", "Typed text message in between", has_audio=False),
        _turn(4, "assistant", "Voice four after text", has_audio=True, duration_ms=300),
    ]
    _route_audio(app, {1: 0.3, 2: 0.3, 4: 0.3})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )

    _msg(app, 1).locator(".play-button").click()

    app.page.wait_for_function(
        """() => {
            const audio = document.querySelector('audio[hidden]');
            return window.__playbackLog.length >= 2
                && audio
                && audio.ended
                && audio.src.includes('/turns/2/audio');
        }""",
        timeout=10_000,
    )
    # Give ample time to confirm nothing advances past the text message.
    app.page.wait_for_timeout(400)

    assert _played_turn_ids(app) == [1, 2]
    _expect_reset_idle(_msg(app, 1))
    _expect_reset_idle(_msg(app, 2))
    _expect_reset_idle(_msg(app, 4))


def test_auto_advance_stops_at_pending_or_unplayable_msg_bubble(app: AppHarness) -> None:
    """A pending/failed voice bubble (`.msg` without playable audio) stops auto-advance."""
    turns = [
        _turn(1, "user", "Voice one", has_audio=True, duration_ms=300),
        _turn(2, "assistant", "Voice two", has_audio=True, duration_ms=300),
    ]
    _route_audio(app, {1: 0.3, 2: 0.3})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )

    # Insert a pending voice bubble (`.msg.user[data-voice-pending]`) between 1 and 2.
    app.page.evaluate(
        """() => {
            const first = document.querySelector('#chat .msg[data-turn-id="1"]');
            const pending = document.createElement("div");
            pending.className = "msg user";
            pending.dataset.voicePending = "true";
            pending.textContent = "Sending voice message...";
            first.after(pending);
        }"""
    )

    _msg(app, 1).locator(".play-button").click()
    app.page.wait_for_function(
        """() => {
            const audio = document.querySelector('audio[hidden]');
            return audio && audio.ended && audio.src.includes('/turns/1/audio');
        }""",
        timeout=8_000,
    )
    app.page.wait_for_timeout(350)

    assert _played_turn_ids(app) == [1]
    _expect_reset_idle(_msg(app, 1))
    _expect_reset_idle(_msg(app, 2))


def test_manual_pause_and_stop_playback_halt_auto_advance(app: AppHarness) -> None:
    """Manual pause keeps position and does not auto-advance; stopPlayback() halts the chain."""
    turns = [
        _turn(1, "user", "Long voice one", has_audio=True, duration_ms=4000),
        _turn(2, "assistant", "Voice two", has_audio=True, duration_ms=4000),
    ]
    _route_audio(app, {1: 4.0, 2: 4.0})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )

    btn1 = _msg(app, 1).locator(".play-button")
    btn1.click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.25; }",
        timeout=8_000,
    )

    # Manual pause via Play/Pause toggle.
    btn1.click()
    expect(btn1).to_have_attribute("aria-label", "Play message audio")
    app.page.wait_for_timeout(250)
    assert _played_turn_ids(app) == [1]
    paused_at = cast("float", app.page.evaluate("() => document.querySelector('audio[hidden]').currentTime"))
    assert paused_at > 0.2
    # Waveform retains paused progress (was NOT wiped to 0).
    assert _msg(app, 1).locator(".wave-bar.played").count() > 0

    # Resume from paused position, then simulate Talk pressed (`Companion.stopPlayback()`).
    btn1.click()
    app.page.wait_for_function(
        "(t) => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime >= t; }",
        arg=paused_at,
        timeout=8_000,
    )
    app.page.evaluate("() => window.Companion.stopPlayback()")
    expect(btn1).to_have_attribute("aria-label", "Play message audio")
    app.page.wait_for_timeout(250)
    assert _played_turn_ids(app) == [1, 1]  # resumed turn 1, never advanced to turn 2
    assert app.page.evaluate("() => document.querySelector('audio[hidden]').paused") is True


def test_live_assistant_speech_prevents_auto_advance(app: AppHarness) -> None:
    """If live assistant speech starts before the clip ends, auto-advance must NOT fire."""
    turns = [
        _turn(1, "user", "Voice one", has_audio=True, duration_ms=600),
        _turn(2, "assistant", "Voice two", has_audio=True, duration_ms=600),
    ]
    _route_audio(app, {1: 0.6, 2: 0.6})
    _install_playback_recorder(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    for row in turns:
        app.receive({**row, "type": "transcript", "session_id": "test-session"})
        app.receive({**row, "type": "transcript_audio", "session_id": "test-session"})
    app.page.route(
        "**/api/sessions/test-session/turns/*/audio",
        lambda route: _serve_ranged(route, _wav_bytes(0.6)),
    )

    first = app.page.locator('#chat .msg[data-turn-id="1"]')
    first.locator(".play-button").click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.1; }",
        timeout=8_000,
    )

    # Live assistant speech starts before clip 1 ends.
    app.receive({"type": "presence", "state": "speaking"})

    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && (a.ended || a.paused); }",
        timeout=8_000,
    )
    app.page.wait_for_timeout(350)

    assert _played_turn_ids(app) == [1]


def test_switching_conversations_or_detaching_stops_auto_advance(app: AppHarness) -> None:
    """Switching conversations or detaching a message container stops auto-advance cleanly."""
    turns_a = [
        _turn(1, "user", "Session A clip 1", duration_ms=500, session_id=SESSION),
        _turn(2, "assistant", "Session A clip 2", duration_ms=500, session_id=SESSION),
    ]
    turns_b = [
        _turn(10, "user", "Session B clip 10", duration_ms=500, session_id=OTHER_SESSION),
        _turn(11, "assistant", "Session B clip 11", duration_ms=500, session_id=OTHER_SESSION),
    ]
    _route_audio(app, {1: 0.5, 2: 0.5}, session_id=SESSION)
    _route_audio(app, {10: 0.5, 11: 0.5}, session_id=OTHER_SESSION)
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns_a)

    _msg(app, 1, SESSION).locator(".play-button").click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.1; }",
        timeout=8_000,
    )

    # Switch to session B while clip 1 is playing (detaches session A's messages).
    _open_session(app, OTHER_SESSION, turns_b)

    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && (a.paused || a.ended); }",
        timeout=8_000,
    )
    app.page.wait_for_timeout(350)

    assert _played_turn_ids(app) == [1]
    _expect_reset_idle(_msg(app, 10, OTHER_SESSION))
    _expect_reset_idle(_msg(app, 11, OTHER_SESSION))

    # Also prove that detaching a container WITH siblings still intact inside the detached fragment
    # does NOT auto-advance into the detached sibling when clip 10 finishes.
    _msg(app, 10, OTHER_SESSION).locator(".play-button").click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.src.includes('/turns/10/audio') && a.currentTime > 0.1; }",
        timeout=8_000,
    )
    app.page.evaluate(
        """() => {
            const frag = document.createElement('div');
            const m10 = document.querySelector('#chat .msg[data-turn-id="10"]');
            const m11 = document.querySelector('#chat .msg[data-turn-id="11"]');
            frag.append(m10, m11); // detached container keeping m10.nextElementSibling === m11
            window.__detachedPair = frag;
        }"""
    )
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/10/audio'); }",
        timeout=8_000,
    )
    app.page.wait_for_timeout(350)
    assert _played_turn_ids(app) == [1, 10]


def test_audio_error_on_next_clip_stops_cleanly_without_skipping(app: AppHarness) -> None:
    """If the next clip errors while loading/playing, stop cleanly; do not spin or skip to clip 3."""
    turns = [
        _turn(1, "user", "Voice one ok", duration_ms=300),
        _turn(2, "assistant", "Voice two broken", duration_ms=300),
        _turn(3, "user", "Voice three ok", duration_ms=300),
    ]
    _route_audio(app, {1: 0.3, 2: None, 3: 0.3})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )

    _msg(app, 1).locator(".play-button").click()

    app.page.wait_for_function(
        """() => {
            const audio = document.querySelector('audio[hidden]');
            return window.__playbackLog.length >= 2 && audio && audio.paused;
        }""",
        timeout=10_000,
    )
    app.page.wait_for_timeout(400)

    assert _played_turn_ids(app) == [1, 2]
    assert app.page.evaluate("() => window.Companion.isPlaying()") is False
    _expect_reset_idle(_msg(app, 1))
    _expect_reset_idle(_msg(app, 2))
    _expect_reset_idle(_msg(app, 3))


def test_auto_advance_ignores_stale_resume_at_on_next_clip(app: AppHarness) -> None:
    """When auto-advancing to a clip that had a stale `data-resume-at`, start it cleanly from 0."""
    turns = [
        _turn(1, "user", "Voice one", duration_ms=300),
        _turn(2, "assistant", "Voice two", duration_ms=1500),
    ]
    _route_audio(app, {1: 0.3, 2: 1.5})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )

    # Plant a stale data-resume-at on turn 2 (e.g. from an earlier interrupted live stream).
    app.page.evaluate(
        """() => {
            const btn = document.querySelector('#chat .msg[data-turn-id="2"] .play-button');
            btn.dataset.resumeAt = "1.2";
        }"""
    )

    _msg(app, 1).locator(".play-button").click()

    app.page.wait_for_function(
        """() => {
            const a = document.querySelector('audio[hidden]');
            return window.__playbackLog.length >= 2 && a && a.src.includes('/turns/2/audio') && !a.paused && a.currentTime > 0.05;
        }""",
        timeout=10_000,
    )
    current_time = cast("float", app.page.evaluate("() => document.querySelector('audio[hidden]').currentTime"))
    assert current_time < 0.8, f"auto-advanced clip jumped to stale resumeAt: {current_time}s"
    assert _msg(app, 2).locator(".play-button").get_attribute("data-resume-at") is None


@pytest.mark.parametrize("width", [*PHONE_WIDTHS, DESKTOP_WIDTH])
def test_auto_advance_scrolls_offscreen_next_message_into_view_only_when_needed(
    app: AppHarness, width: int
) -> None:
    """Scrolls off-screen next voice bubble into view without jumping when already visible; fits 320-414px."""
    app.page.set_viewport_size({"width": width, "height": 740})
    turns = [
        _turn(
            idx,
            "user" if idx % 2 else "assistant",
            f"Voice turn {idx} with enough text for a realistic conversation bubble.",
            has_audio=True,
            duration_ms=350,
        )
        for idx in range(1, 21)
    ]
    _route_audio(app, {idx: 0.35 for idx in range(1, 21)})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )

    # Scroll to top so turn 1 is visible, then measure the last visible turn and the one just below it.
    target_pair = cast(
        "dict[str, int]",
        app.page.evaluate(
            """() => {
                const chat = document.getElementById('chat');
                chat.scrollTop = 0;
                const box = chat.getBoundingClientRect();
                const msgs = [...chat.querySelectorAll('.msg[data-turn-id]')];
                // Find the last message that is fully visible at scrollTop=0, whose next sibling is off-screen.
                for (let i = 0; i < msgs.length - 1; i += 1) {
                    const cur = msgs[i].getBoundingClientRect();
                    const nxt = msgs[i + 1].getBoundingClientRect();
                    if (cur.top >= box.top && cur.bottom <= box.bottom && nxt.bottom > box.bottom + 10) {
                        return { visibleA: Number(msgs[0].dataset.turnId), visibleB: Number(msgs[1].dataset.turnId),
                                 edgeTurn: Number(msgs[i].dataset.turnId), offscreenTurn: Number(msgs[i + 1].dataset.turnId) };
                    }
                }
                return null;
            }"""
        ),
    )
    assert target_pair is not None, f"could not locate an off-screen boundary at width={width}"

    # 1) When BOTH clip 1 and clip 2 are already completely visible, advancing 1 -> 2 must NOT jump scrollTop.
    before_scroll = cast("float", app.page.evaluate("() => document.getElementById('chat').scrollTop"))
    _msg(app, target_pair["visibleA"]).locator(".play-button").click()
    app.page.wait_for_function(
        "(tid) => { const a = document.querySelector('audio[hidden]'); return a && a.src.includes(`/turns/${tid}/audio`) && !a.paused; }",
        arg=target_pair["visibleB"],
        timeout=8_000,
    )
    # Pause clip 2 so chain stops here.
    app.page.evaluate("() => window.Companion.stopPlayback()")
    after_visible_scroll = cast("float", app.page.evaluate("() => document.getElementById('chat').scrollTop"))
    assert abs(after_visible_scroll - before_scroll) <= 1.0, (
        f"scrolled unnecessarily when next clip was already visible: {before_scroll} -> {after_visible_scroll}"
    )

    # 2) Now play the edge turn whose next voice message is below the fold; auto-advance MUST scroll it into view.
    _msg(app, target_pair["edgeTurn"]).locator(".play-button").click()
    app.page.wait_for_function(
        "(tid) => { const a = document.querySelector('audio[hidden]'); return a && a.src.includes(`/turns/${tid}/audio`) && !a.paused; }",
        arg=target_pair["offscreenTurn"],
        timeout=8_000,
    )
    app.page.evaluate("() => window.Companion.stopPlayback()")
    # Wait for any smooth scroll to settle.
    app.page.evaluate(
        """() => new Promise((done) => {
            const chat = document.getElementById('chat');
            let last = chat.scrollTop;
            let still = 0;
            const tick = () => {
                if (Math.abs(chat.scrollTop - last) < 0.5) still += 1;
                else { still = 0; last = chat.scrollTop; }
                if (still >= 8) done(); else requestAnimationFrame(tick);
            };
            requestAnimationFrame(tick);
        })"""
    )

    visibility = cast(
        "dict[str, float]",
        app.page.evaluate(
            """(tid) => {
                const chat = document.getElementById('chat');
                const chatBox = chat.getBoundingClientRect();
                const msgBox = chat.querySelector(`.msg[data-turn-id="${tid}"]`).getBoundingClientRect();
                return {
                    chatTop: chatBox.top,
                    chatBottom: chatBox.bottom,
                    msgTop: msgBox.top,
                    msgBottom: msgBox.bottom,
                    pageOverflow: document.documentElement.scrollWidth - window.innerWidth,
                };
            }""",
            target_pair["offscreenTurn"],
        ),
    )
    assert visibility["msgTop"] >= visibility["chatTop"] - 2, f"offscreen next clip not scrolled in (top): {visibility}"
    assert visibility["msgBottom"] <= visibility["chatBottom"] + 2, (
        f"offscreen next clip not scrolled in (bottom): {visibility}"
    )
    assert visibility["pageOverflow"] <= 0.5, f"horizontal overflow at {width}px: {visibility}"

    # Verify every voice-wave element stays inside its own bubble container.
    escaped = cast(
        "list[str]",
        app.page.evaluate(
            """() => {
                const out = [];
                for (const bubble of document.querySelectorAll('#chat .msg')) {
                    const box = bubble.getBoundingClientRect();
                    if (box.width === 0) continue;
                    for (const child of bubble.querySelectorAll('.play-button, .wave-bars, .voice-duration')) {
                        const r = child.getBoundingClientRect();
                        if (r.left < box.left - 0.5 || r.right > box.right + 0.5) {
                            out.push(`${child.className} escaped bubble ${bubble.dataset.turnId}`);
                        }
                    }
                }
                return out;
            }"""
        ),
    )
    assert escaped == [], f"elements escaped bubble at {width}px: {escaped}"


def test_history_session_turns_container_auto_advances_too(app: AppHarness) -> None:
    """Any `#session-turns` history container observed by Companion also supports auto-advance."""
    _route_audio(app, {101: 0.3, 102: 0.3})
    _install_playback_recorder(app)
    app.page.evaluate(
        """() => {
            const container = document.createElement('div');
            container.id = 'session-turns';
            for (const [id, role] of [[101, 'user'], [102, 'assistant']]) {
                const msg = document.createElement('div');
                msg.className = `msg ${role}`;
                msg.dataset.turnId = String(id);
                container.appendChild(msg);
                window.Companion.addPlayButton(
                    msg,
                    `/api/sessions/voice-chain-session/turns/${id}/audio`,
                    { durationMs: 300, transcript: `History clip ${id}` },
                );
            }
            document.body.appendChild(container);
        }"""
    )

    app.page.locator('#session-turns .msg[data-turn-id="101"] .play-button').click()
    app.page.wait_for_function(
        """() => {
            const audio = document.querySelector('audio[hidden]');
            return window.__playbackLog.length >= 2
                && audio
                && audio.ended
                && audio.src.includes('/turns/102/audio');
        }""",
        timeout=10_000,
    )
    assert _played_turn_ids(app) == [101, 102]
    _expect_reset_idle(app.page.locator('#session-turns .msg[data-turn-id="101"]'))
    _expect_reset_idle(app.page.locator('#session-turns .msg[data-turn-id="102"]'))


@pytest.fixture
def v61_app(
    monkeypatch: pytest.MonkeyPatch,
    dom_browser: Browser,
    request: pytest.FixtureRequest,
) -> AppHarness:
    monkeypatch.setenv("THERAPY_DOM_CAPTURE_V61", "1")
    return cast(AppHarness, request.getfixturevalue("app"))


def test_v61_legacy_shell_auto_advances_and_stops_on_text(
    v61_app: AppHarness,
) -> None:
    """Legacy `app.js` shell (`THERAPY_DOM_CAPTURE_V61=1`) shares `companion.js` and auto-advances identically."""
    app = v61_app

    turns = [
        _turn(1, "user", "v61 clip 1", has_audio=True, duration_ms=300),
        _turn(2, "assistant", "v61 clip 2", has_audio=True, duration_ms=300),
        _turn(3, "user", "v61 text stop", has_audio=False),
        _turn(4, "assistant", "v61 clip 4", has_audio=True, duration_ms=300),
    ]
    _route_audio(app, {1: 0.3, 2: 0.3, 4: 0.3})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )

    _msg(app, 1).locator(".play-button").click()
    app.page.wait_for_function(
        """() => {
            const audio = document.querySelector('audio[hidden]');
            return window.__playbackLog.length >= 2
                && audio
                && audio.ended
                && audio.src.includes('/turns/2/audio');
        }""",
        timeout=10_000,
    )
    app.page.wait_for_timeout(350)
    assert _played_turn_ids(app) == [1, 2]
    _expect_reset_idle(_msg(app, 1))
    _expect_reset_idle(_msg(app, 2))
    _expect_reset_idle(_msg(app, 4))


def test_play_message_honors_auto_advance_enabled_option(
    app: AppHarness,
) -> None:
    """`playMessage(msgEl)` auto-advances by default, and stays single-clip when `autoAdvanceEnabled: false`."""
    turns = [
        _turn(1, "assistant", "Voice reply one", has_audio=True, duration_ms=300),
        _turn(2, "assistant", "Voice reply two", has_audio=True, duration_ms=300),
    ]
    _route_audio(app, {1: 0.3, 2: 0.3})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )

    # First perform a user click on body so strict autoplay gesture is satisfied.
    app.page.locator("body").click(position={"x": 10, "y": 10})
    started_single = app.page.evaluate(
        "() => window.Companion.playMessage(document.querySelector('#chat .msg[data-turn-id=\"1\"]'), { autoAdvanceEnabled: false })"
    )
    assert started_single is True
    app.page.wait_for_function(
        """() => {
            const audio = document.querySelector('audio[hidden]');
            return audio && audio.ended && audio.src.includes('/turns/1/audio');
        }""",
        timeout=8_000,
    )
    app.page.wait_for_timeout(350)
    assert _played_turn_ids(app) == [1]

    # Default playMessage() auto-advances through the voice chain.
    started_chain = app.page.evaluate(
        "() => window.Companion.playMessage(document.querySelector('#chat .msg[data-turn-id=\"1\"]'))"
    )
    assert started_chain is True

    app.page.wait_for_function(
        """() => {
            const audio = document.querySelector('audio[hidden]');
            return window.__playbackLog.length >= 3
                && audio
                && audio.ended
                && audio.src.includes('/turns/2/audio');
        }""",
        timeout=10_000,
    )
    assert _played_turn_ids(app) == [1, 1, 2]
    _expect_reset_idle(_msg(app, 1))
    _expect_reset_idle(_msg(app, 2))


def test_session_new_and_session_deleted_halt_playback_and_chain(app: AppHarness) -> None:
    """Starting a new conversation or deleting the playing conversation halts playback and auto-advance."""
    turns = [
        _turn(1, "user", "Voice one", has_audio=True, duration_ms=1500),
        _turn(2, "assistant", "Voice two", has_audio=True, duration_ms=1500),
    ]
    _route_audio(app, {1: 1.5, 2: 1.5})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )

    _msg(app, 1).locator(".play-button").click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.1; }",
        timeout=8_000,
    )
    app.page.evaluate(
        '(id) => document.dispatchEvent(new CustomEvent("therapy:session-deleted", { detail: { sessionId: id } }))',
        SESSION,
    )
    assert app.page.evaluate("() => document.querySelector('audio[hidden]').paused") is True
    app.page.wait_for_timeout(250)
    assert _played_turn_ids(app) == [1]

    # Play again, then dispatch therapy:session-new.
    _msg(app, 1).locator(".play-button").click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused; }",
        timeout=8_000,
    )
    app.page.evaluate('() => document.dispatchEvent(new CustomEvent("therapy:session-new", { detail: {} }))')
    assert app.page.evaluate("() => document.querySelector('audio[hidden]').paused") is True
    app.page.wait_for_timeout(250)
    assert _played_turn_ids(app) == [1, 1]


def test_auto_advance_restarts_finished_clip_from_zero_and_respects_reduced_motion(
    app: AppHarness,
) -> None:
    """Playing clip 2 manually to completion, then playing clip 1 -> auto-advances clip 2 from 0 with reduced motion."""
    app.page.emulate_media(reduced_motion="reduce")
    turns = [
        _turn(1, "user", "First clip", has_audio=True, duration_ms=300),
        _turn(2, "assistant", "Second clip", has_audio=True, duration_ms=300),
    ]
    _route_audio(app, {1: 0.3, 2: 0.3})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )

    # Play clip 2 alone first and let it finish cleanly.
    _msg(app, 2).locator(".play-button").click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/2/audio'); }",
        timeout=8_000,
    )
    _expect_reset_idle(_msg(app, 2))

    # Now play clip 1 -> clip 2 must auto-advance cleanly from 0.
    _msg(app, 1).locator(".play-button").click()
    app.page.wait_for_function(
        """() => {
            const a = document.querySelector('audio[hidden]');
            return window.__playbackLog.length >= 3 && a && a.ended && a.src.includes('/turns/2/audio');
        }""",
        timeout=10_000,
    )
    assert _played_turn_ids(app) == [2, 1, 2]
    times = cast("list[float]", app.page.evaluate("() => window.__playbackLog.map((e) => e.currentTimeAtCall)"))
    assert all(t == 0 for t in times), f"replayed clip did not start from 0: {times}"
    _expect_reset_idle(_msg(app, 1))
    _expect_reset_idle(_msg(app, 2))


def test_reduced_motion_offscreen_auto_advance_uses_auto_behavior(app: AppHarness) -> None:
    """Offscreen auto-advance under prefers-reduced-motion: reduce must pass behavior='auto'."""
    app.page.emulate_media(reduced_motion="reduce")
    app.page.set_viewport_size({"width": 390, "height": 740})
    turns = [
        _turn(idx, "user" if idx % 2 else "assistant", f"Turn {idx} text.", has_audio=True, duration_ms=500)
        for idx in range(1, 22)
    ]
    _route_audio(app, {idx: 0.5 for idx in range(1, 22)})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )

    pair = cast(
        "dict[str, int] | None",
        app.page.evaluate(
            """() => {
                window.__scrollCalls = [];
                const orig = Element.prototype.scrollIntoView;
                Element.prototype.scrollIntoView = function(opts) {
                    window.__scrollCalls.push({
                        turnId: Number(this.dataset?.turnId || 0),
                        behavior: opts?.behavior,
                        block: opts?.block,
                    });
                    return orig.call(this, opts);
                };
                const chat = document.getElementById('chat');
                chat.scrollTop = 0;
                const box = chat.getBoundingClientRect();
                const msgs = [...chat.querySelectorAll('.msg[data-turn-id]')];
                for (let i = 0; i < msgs.length - 1; i += 1) {
                    const cur = msgs[i].getBoundingClientRect();
                    const nxt = msgs[i + 1].getBoundingClientRect();
                    if (cur.top >= box.top && cur.bottom <= box.bottom + 4 && nxt.bottom > box.bottom + 10) {
                        return { edge: Number(msgs[i].dataset.turnId), next: Number(msgs[i + 1].dataset.turnId) };
                    }
                }
                for (let i = 0; i < msgs.length - 1; i += 1) {
                    const cur = msgs[i].getBoundingClientRect();
                    const nxt = msgs[i + 1].getBoundingClientRect();
                    if (cur.bottom > box.top && cur.top < box.bottom && nxt.bottom > box.bottom + 10) {
                        return { edge: Number(msgs[i].dataset.turnId), next: Number(msgs[i + 1].dataset.turnId) };
                    }
                }
                return null;
            }"""
        ),
    )
    assert pair is not None
    _msg(app, pair["edge"]).locator(".play-button").evaluate("btn => btn.click()")
    app.page.evaluate(
        """() => {
            const chat = document.getElementById('chat');
            chat.scrollTop = 0;
            window.__scrollCalls = [];
        }"""
    )
    # Also verify `pair["edge"]` stays visible while `pair["next"]` is offscreen right after scrollTop=0.
    diag = cast(
        "dict[str, object]",
        app.page.evaluate(
            """({ edge, next }) => {
                const chat = document.getElementById('chat');
                const box = chat.getBoundingClientRect();
                const cur = document.querySelector(`#chat .msg[data-turn-id="${edge}"]`).getBoundingClientRect();
                const nxt = document.querySelector(`#chat .msg[data-turn-id="${next}"]`).getBoundingClientRect();
                return { boxBottom: box.bottom, curTop: cur.top, curBottom: cur.bottom, nxtTop: nxt.top, nxtBottom: nxt.bottom, winH: window.innerHeight };
            }""",
            pair,
        ),
    )
    app.page.wait_for_function(
        "(tid) => { const a = document.querySelector('audio[hidden]'); return a && a.src.includes(`/turns/${tid}/audio`) && !a.paused; }",
        arg=pair["next"],
        timeout=8_000,
    )
    app.page.evaluate("() => window.Companion.stopPlayback()")
    calls = cast("list[dict[str, object]]", app.page.evaluate("() => window.__scrollCalls"))
    matching = [c for c in calls if c["turnId"] == pair["next"]]
    assert matching, (calls, diag, pair)
    assert all(c["behavior"] == "auto" for c in matching), calls


def test_reader_scrolled_away_is_not_pulled_back_on_auto_advance(app: AppHarness) -> None:
    """When the reader scrolls far up away from the playing clip, advancing does not hijack scroll."""
    app.page.set_viewport_size({"width": 390, "height": 520})
    turns = [
        _turn(idx, "user" if idx % 2 else "assistant", f"Message {idx} padding text.", has_audio=True, duration_ms=450)
        for idx in range(1, 21)
    ]
    _route_audio(app, {idx: 0.45 for idx in range(1, 21)})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )
    app.page.evaluate("() => { const c = document.getElementById('chat'); c.scrollTop = c.scrollHeight; }")

    _msg(app, 19).locator(".play-button").click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.src.includes('/turns/19/audio') && !a.paused; }",
        timeout=8_000,
    )
    app.page.evaluate("() => { const c = document.getElementById('chat'); c.scrollTop = 0; }")
    assert cast("float", app.page.evaluate("() => document.getElementById('chat').scrollTop")) == 0

    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.src.includes('/turns/20/audio') && !a.paused; }",
        timeout=8_000,
    )
    app.page.evaluate("() => window.Companion.stopPlayback()")
    app.page.wait_for_timeout(150)
    after = cast("float", app.page.evaluate("() => document.getElementById('chat').scrollTop"))
    assert after <= 1.0, f"auto-advance pulled reader away from top of history: scrollTop={after}"


def test_slow_session_switch_disarms_auto_advance_before_old_transcript_unmounts(
    app: AppHarness,
) -> None:
    """Holding /api/voice/disconnect leaves the old transcript mounted; neither a playing clip nor a newly tapped clip may auto-advance."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _route_audio(app, {1: 0.4, 2: 0.4, 3: 0.4}, session_id="test-session")
    _install_playback_recorder(app)
    for tid in (1, 2, 3):
        app.receive({
            "type": "transcript",
            "role": "assistant" if tid % 2 == 0 else "user",
            "id": tid,
            "session_id": "test-session",
            "text": f"Old clip {tid}",
            "language": "en",
            "has_audio": True,
            "audio_duration_ms": 400,
        })
        app.receive({
            "type": "transcript_audio",
            "role": "assistant" if tid % 2 == 0 else "user",
            "id": tid,
            "session_id": "test-session",
            "has_audio": True,
            "audio_duration_ms": 400,
        })
    expect(app.page.locator('#chat .msg[data-turn-id="3"] .play-button')).to_have_count(1)

    # 0. Completing a persona pick while the live conversation is connected and has turns (no switch triggered) leaves auto-advance intact.
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:persona-picked', { detail: { persona: 'nico' } }))"
    )
    app.page.locator('#chat .msg[data-turn-id="2"] .play-button').click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/3/audio'); }",
        timeout=8_000,
    )
    assert _played_turn_ids(app) == [2, 3], f"non-switching live persona pick blocked auto-advance: {_played_turn_ids(app)}"
    app.page.evaluate("() => { window.__playbackLog = []; }")

    app.api["/api/sessions/slow-next-session"] = {
        "session": {"id": "slow-next-session", "title": "Next", "persona": "luna"},
        "turns": [],
    }
    held_disconnect: list[Route] = []
    app.page.route("**/api/voice/disconnect**", lambda r: held_disconnect.append(r))

    # 1. Start clip 1 (wait until playback actually begins so it is no longer awaitingLoad),
    # then open another conversation while disconnect hangs (old transcript stays mounted!).
    app.page.locator('#chat .msg[data-turn-id="1"] .play-button').click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.readyState >= 2 && a.currentTime > 0 && a.src.includes('/turns/1/audio'); }",
        timeout=8_000,
    )
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-open', { detail: { sessionId: 'slow-next-session' } }))"
    )
    for _ in range(40):
        if held_disconnect:
            break
        app.page.wait_for_timeout(50)
    assert held_disconnect, "expected /api/voice/disconnect to be held"
    expect(app.page.locator('#chat .msg[data-turn-id="2"]')).to_have_count(1)
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/1/audio'); }",
        timeout=8_000,
    )
    app.page.wait_for_timeout(300)
    assert _played_turn_ids(app) == [1], f"clip 1 auto-advanced during slow switch: {_played_turn_ids(app)}"

    # 2. Tap clip 2 while the old transcript is STILL mounted and disconnect is still held -> must NOT auto-advance to clip 3!
    app.page.locator('#chat .msg[data-turn-id="2"] .play-button').click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/2/audio'); }",
        timeout=8_000,
    )
    app.page.wait_for_timeout(300)
    assert _played_turn_ids(app) == [1, 2], f"clip 2 started mid-switch auto-advanced to 3: {_played_turn_ids(app)}"

    # 3. Trigger More -> End conversation while the switch is still pending, then fail /api/voice/disconnect with HTTP 500.
    app.page.evaluate("() => document.dispatchEvent(new CustomEvent('therapy:session-end-live', { detail: {} }))")
    app.page.wait_for_timeout(50)
    for r in list(held_disconnect):
        try:
            r.fulfill(status=500, content_type="application/json", body='{"detail":"disconnect failed"}')
        except Exception:
            pass
    app.page.wait_for_timeout(150)
    for r in list(held_disconnect):
        try:
            r.fulfill(status=500, content_type="application/json", body='{"detail":"disconnect failed"}')
        except Exception:
            pass
    app.page.unroute("**/api/voice/disconnect**")
    app.page.wait_for_timeout(200)
    expect(app.page.locator('#chat .msg[data-turn-id="2"]')).to_have_count(1)
    app.page.locator('#chat .msg[data-turn-id="2"] .play-button').click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/3/audio'); }",
        timeout=8_000,
    )
    assert _played_turn_ids(app) == [1, 2, 2, 3], f"failed overlapped End left auto-advance blocked: {_played_turn_ids(app)}"


def test_play_message_auto_advance_false_honored_on_resume_and_already_playing(
    app: AppHarness,
) -> None:
    """Passing autoAdvanceEnabled=false to playMessage must override an existing paused or active selection."""
    turns = [
        _turn(1, "assistant", "Clip 1", has_audio=True, duration_ms=500),
        _turn(2, "assistant", "Clip 2", has_audio=True, duration_ms=500),
    ]
    _route_audio(app, {1: 0.5, 2: 0.5})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )

    _msg(app, 1).locator(".play-button").click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.readyState >= 2; }",
        timeout=8_000,
    )
    _msg(app, 1).locator(".play-button").click()
    app.page.wait_for_function("() => document.querySelector('audio[hidden]').paused", timeout=8_000)

    resumed = app.page.evaluate(
        "() => window.Companion.playMessage(document.querySelector('#chat .msg[data-turn-id=\"1\"]'), { autoAdvanceEnabled: false })"
    )
    assert resumed is True
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/1/audio'); }",
        timeout=8_000,
    )
    app.page.wait_for_timeout(300)
    assert _played_turn_ids(app) == [1, 1], f"resume ignored autoAdvanceEnabled=false: {_played_turn_ids(app)}"

    _msg(app, 1).locator(".play-button").click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && !a.ended && a.src.includes('/turns/1/audio'); }",
        timeout=8_000,
    )
    already = app.page.evaluate(
        "() => window.Companion.playMessage(document.querySelector('#chat .msg[data-turn-id=\"1\"]'), { autoAdvanceEnabled: false })"
    )
    assert already is True
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/1/audio'); }",
        timeout=8_000,
    )
    app.page.wait_for_timeout(300)
    assert _played_turn_ids(app) == [1, 1, 1], f"already-playing ignored autoAdvanceEnabled=false: {_played_turn_ids(app)}"


def test_paused_seek_to_end_does_not_auto_advance(app: AppHarness) -> None:
    """Pressing End on a paused waveform must not start clip 2 even when WebKit fires ended."""
    turns = [
        _turn(1, "user", "Clip 1", has_audio=True, duration_ms=600),
        _turn(2, "assistant", "Clip 2", has_audio=True, duration_ms=600),
    ]
    _route_audio(app, {1: 0.6, 2: 0.6})
    _install_playback_recorder(app)
    _open_session(app, SESSION, turns)
    app.page.wait_for_function(
        """() => {
            const portrait = document.querySelector('.companion-portrait');
            return !portrait || portrait.getBoundingClientRect().height < 1;
        }"""
    )

    _msg(app, 1).locator(".play-button").click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    _msg(app, 1).locator(".play-button").click()
    app.page.wait_for_function("() => document.querySelector('audio[hidden]').paused", timeout=8_000)

    app.page.evaluate(
        """() => {
            window.__pausedEndReceipts = [];
            const orig = window.PresentationReceipts;
            if (orig) {
                window.PresentationReceipts = Object.freeze({
                    ...orig,
                    audioCompleted(node, audio) {
                        window.__pausedEndReceipts.push(Number(node?.dataset?.turnId || 0));
                        return orig.audioCompleted(node, audio);
                    },
                });
            }
        }"""
    )
    bars = _msg(app, 1).locator(".wave-bars")
    bars.focus()
    app.page.keyboard.press("End")
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && Number.isFinite(a.duration) && a.currentTime >= a.duration - 0.05; }",
        timeout=8_000,
    )
    app.page.wait_for_timeout(350)
    assert _played_turn_ids(app) == [1], f"paused End seek auto-advanced to clip 2: {_played_turn_ids(app)}"
    assert app.page.evaluate("() => document.querySelector('audio[hidden]').paused") is True
    assert app.page.evaluate("() => window.__pausedEndReceipts") == []
    assert int(bars.get_attribute("aria-valuenow") or "0") >= 95


@pytest.mark.parametrize("dom_browser", ["chromium"], indirect=True)
def test_v62_hands_free_admission_stops_archive_playback(app: AppHarness) -> None:
    """Speaking in hands-free mode in v62 (ledger promote -> userSpeakingBegan) pauses archive playback."""
    import os

    from tests.suites.dom.ramp_microphone import WAIT_MS, go_live
    from tests.suites.dom.test_a_hands_free_turn_ends_when_the_microphone_stops_delivering import (
        _PAGE_AUDIO_MICROPHONE,  # pyright: ignore[reportPrivateUsage]
    )

    app.page.add_init_script(_PAGE_AUDIO_MICROPHONE)
    app.reopen()
    app.page.locator("body").click(position={"x": 10, "y": 10})
    kind = "worklet" if os.environ.get("THERAPY_DOM_CAPTURE_WORKLET") == "1" else "mstp"
    go_live(app, kind=kind)
    _route_audio(app, {1: 10.0, 2: 1.0}, session_id="test-session")
    _install_playback_recorder(app)
    app.receive({
        "type": "transcript",
        "role": "assistant",
        "id": 1,
        "session_id": "test-session",
        "text": "Long archived reply.",
        "language": "en",
        "has_audio": True,
        "audio_duration_ms": 10_000,
    })
    app.receive({
        "type": "transcript_audio",
        "role": "assistant",
        "id": 1,
        "session_id": "test-session",
        "has_audio": True,
        "audio_duration_ms": 10_000,
    })
    btn = app.page.locator('#chat .msg[data-turn-id="1"] .play-button')
    expect(btn).to_have_count(1)
    btn.click()
    app.page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.05; }",
        timeout=8_000,
    )

    app.page.click("#hands-free")
    app.page.wait_for_function(
        """() => captureGraph.ledger ? !pushToTalk && captureSource !== null
          : captureStreamMode === 'pre-roll'""",
        timeout=WAIT_MS,
    )
    app.page.evaluate("() => { void window.__playPageTone(0.8); }")
    app.page.wait_for_function("() => window.Turn.state === 'capturing'", timeout=WAIT_MS)
    assert app.page.evaluate("() => document.querySelector('audio[hidden]').paused") is True
