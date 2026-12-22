"""Integration DOM tests for tap-to-seek/drag-to-scrub × auto-advance playback.

Drives the shipped client (capture-v62/app.js + companion.js + ui/voice-wave.js
+ styles.css) against real HTTP 206 byte-ranged WAV archives on BOTH Chromium
(strict autoplay policy) and Playwright WebKit at 320 px and 390 px widths.
"""

from __future__ import annotations

import wave
from collections.abc import Generator
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import pytest
from playwright.sync_api import Browser, Locator, Page, Route, expect, sync_playwright

from tests.suites.dom.harness import AppHarness
from tests.utils import current_chrome

pytestmark = pytest.mark.dom

SESSION = "seek-auto-advance-session"
PHONE_WIDTHS = (320, 390)
SAMPLE_PEAKS = "ANh2orOakIaKi3VOOgEAlc2cj7pZhm97epRhTjBkAAAAAAAAAAAAAA=="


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


def _make_wav(seconds: float, rate: int = 8000) -> bytes:
    """Build a real 16-bit mono WAV with non-silent alternating samples."""
    buffer = BytesIO()
    frame_count = max(1, round(seconds * rate))
    pattern = b"\x00\x18\x00\xe8"
    raw = (pattern * ((frame_count // 2) + 1))[: frame_count * 2]
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(raw)
    return buffer.getvalue()


def _serve_ranged(route: Route, body: bytes) -> None:
    """Serve WAV bytes with RFC 9110 byte ranges (200 / 206 / 416)."""
    total = len(body)
    requested = route.request.headers.get("range")
    if not requested:
        route.fulfill(
            status=200,
            content_type="audio/wav",
            headers={"Accept-Ranges": "bytes", "Content-Length": str(total), "Cache-Control": "private, no-store"},
            body=body,
        )
        return
    spec = requested.strip().removeprefix("bytes=")
    first, _, last = spec.partition("-")
    if first:
        start = int(first)
        end = min(int(last), total - 1) if last else total - 1
    else:
        suffix = int(last)
        start = max(total - suffix, 0)
        end = total - 1
    if start >= total or start > end:
        route.fulfill(
            status=416,
            headers={"Accept-Ranges": "bytes", "Content-Range": f"bytes */{total}", "Cache-Control": "private, no-store"},
        )
        return
    chunk = body[start : end + 1]
    route.fulfill(
        status=206,
        content_type="audio/wav",
        headers={
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes {start}-{end}/{total}",
            "Cache-Control": "private, no-store",
            "Content-Length": str(len(chunk)),
        },
        body=chunk,
    )


def _turn(
    turn_id: int,
    role: str,
    text: str,
    *,
    has_audio: bool = True,
    duration_ms: int = 1500,
    session_id: str = SESSION,
) -> dict[str, object]:
    row: dict[str, object] = {
        "id": turn_id,
        "session_id": session_id,
        "role": role,
        "modality": "voice" if has_audio else "text",
        "language": "en",
        "text": text,
        "has_audio": has_audio,
    }
    if has_audio:
        row["audio_duration_ms"] = duration_ms
        row["peaks"] = SAMPLE_PEAKS
    return row


def _route_audio(app: AppHarness, durations: dict[int, float], session_id: str = SESSION) -> None:
    bodies = {tid: _make_wav(dur) for tid, dur in durations.items()}

    def handle(route: Route) -> None:
        url = route.request.url
        for tid, body in bodies.items():
            if f"/api/sessions/{session_id}/turns/{tid}/audio" in url:
                _serve_ranged(route, body)
                return
        route.fulfill(status=404, content_type="text/plain", body="missing audio")

    app.page.route(f"**/api/sessions/{session_id}/turns/*/audio", handle)


def _install_recorders(app: AppHarness) -> None:
    app.page.evaluate(
        """() => {
            window.__playbackLog = [];
            window.__audioElements = new Set();
            window.__completedReceipts = [];
            const realPlay = HTMLMediaElement.prototype.play;
            HTMLMediaElement.prototype.play = function (...args) {
                if (this.hidden) {
                    window.__audioElements.add(this);
                    window.__playbackLog.push({
                        src: this.src,
                        currentTimeAtCall: this.currentTime,
                        elementCount: window.__audioElements.size,
                    });
                }
                return realPlay.apply(this, args);
            };
            const orig = window.PresentationReceipts;
            if (orig) {
                window.PresentationReceipts = Object.freeze({
                    ...orig,
                    audioCompleted(node, audio) {
                        window.__completedReceipts.push(Number(node?.dataset?.turnId || 0));
                        return orig.audioCompleted(node, audio);
                    },
                });
            }
        }"""
    )


def _open_session(app: AppHarness, turns: list[dict[str, object]], width: int) -> None:
    app.page.set_viewport_size({"width": width, "height": 844})
    app.api[f"/api/sessions/{SESSION}"] = {
        "session": {"id": SESSION, "title": "Seek x Auto-Advance", "persona": "luna"},
        "turns": turns,
        "voice_intakes": [],
    }
    app.page.evaluate(
        """(id) => document.dispatchEvent(
            new CustomEvent("therapy:session-open", { detail: { sessionId: id } })
        )""",
        SESSION,
    )
    app.page.wait_for_function(
        """([id, expected]) => {
            const nodes = document.querySelectorAll(`#chat .msg[data-session-id="${id}"]`);
            const portrait = document.querySelector(".companion-portrait");
            const collapsed = !portrait || portrait.getBoundingClientRect().height < 1;
            return nodes.length === expected
                && !document.querySelector("#chat .transcript-loading")
                && collapsed;
        }""",
        arg=[SESSION, len(turns)],
        timeout=10_000,
    )


def _msg(app: AppHarness, turn_id: int) -> Locator:
    return app.page.locator(f'#chat .msg[data-session-id="{SESSION}"][data-turn-id="{turn_id}"]')


def _wave_box(bars: Locator) -> dict[str, float]:
    expect(bars).to_be_visible()
    box = cast(dict[str, float], bars.evaluate("bars => bars.getBoundingClientRect().toJSON()"))
    assert box["width"] > 0
    assert box["height"] > 0
    return box


def _tap_wave(bars: Locator, ratio: float) -> None:
    box = _wave_box(bars)
    x = min(max(0.5, box["width"] * ratio), max(0.5, box["width"] - 0.5))
    bars.click(position={"x": x, "y": box["height"] / 2})


def _played_runs(app: AppHarness) -> list[int]:
    """Return consecutive-deduplicated turn IDs started on the shared hidden <audio>."""
    srcs = cast("list[str]", app.page.evaluate("() => window.__playbackLog.map((e) => e.src)"))
    runs: list[int] = []
    for src in srcs:
        idx = src.find("/turns/")
        if idx < 0:
            continue
        tid_str = src[idx + len("/turns/") :].split("/", 1)[0]
        if tid_str.isdigit():
            tid = int(tid_str)
            if not runs or runs[-1] != tid:
                runs.append(tid)
    return runs


def _assert_single_audio_element(app: AppHarness) -> None:
    count = cast(int, app.page.evaluate("() => window.__audioElements.size"))
    assert count == 1, f"expected shared <audio> element reuse, got {count} elements"


def _expect_reset_idle(msg: Locator) -> None:
    expect(msg.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")
    expect(msg.locator(".wave-bar.played")).to_have_count(0)
    expect(msg.locator(".wave-bars")).to_have_attribute("aria-valuenow", "0")


def _assert_containment(page: Page, width: int, phase: str) -> None:
    issues = cast(
        "list[str]",
        page.evaluate(
            """() => {
                const issues = [];
                const slack = 0.5;
                for (const msg of document.querySelectorAll("#chat .msg:has(.voice-wave)")) {
                    const id = msg.dataset.turnId || "unknown";
                    const msgRect = msg.getBoundingClientRect();
                    const css = getComputedStyle(msg);
                    const content = {
                        left: msgRect.left + parseFloat(css.borderLeftWidth) + parseFloat(css.paddingLeft),
                        right: msgRect.right - parseFloat(css.borderRightWidth) - parseFloat(css.paddingRight),
                        top: msgRect.top + parseFloat(css.borderTopWidth) + parseFloat(css.paddingTop),
                        bottom: msgRect.bottom - parseFloat(css.borderBottomWidth) - parseFloat(css.paddingBottom),
                    };
                    const row = msg.querySelector(".voice-wave-row").getBoundingClientRect();
                    const play = msg.querySelector(".play-button").getBoundingClientRect();
                    const barsWrap = msg.querySelector(".wave-bars");
                    const track = barsWrap.getBoundingClientRect();
                    const durationEl = msg.querySelector(".voice-duration");
                    const duration = durationEl.getBoundingClientRect();
                    for (const [name, box] of [
                        ["voice-wave-row", row],
                        ["play-button", play],
                        ["wave-bars", track],
                        ["voice-duration", duration],
                    ]) {
                        if (box.left < content.left - slack) issues.push(`turn ${id} ${name} left overflow`);
                        if (box.right > content.right + slack) issues.push(`turn ${id} ${name} right overflow`);
                        if (box.top < content.top - slack) issues.push(`turn ${id} ${name} top overflow`);
                        if (box.bottom > content.bottom + slack) issues.push(`turn ${id} ${name} bottom overflow`);
                    }
                    if (play.right > track.left + slack) issues.push(`turn ${id} play overlaps wave-bars`);
                    if (track.right > duration.left + slack) issues.push(`turn ${id} wave-bars overlaps duration`);
                    if (track.height < 44) issues.push(`turn ${id} wave-bars height ${track.height} < 44`);
                    if (play.width < 44 || play.height < 44) issues.push(`turn ${id} play-button < 44x44`);
                    if (getComputedStyle(barsWrap).touchAction !== "pan-y") {
                        issues.push(`turn ${id} touch-action is not pan-y`);
                    }
                    const label = (durationEl.textContent || "").trim();
                    if (!/^\\d+:\\d{2}$/.test(label) || label === "0:00") {
                        issues.push(`turn ${id} bad duration label: ${JSON.stringify(label)}`);
                    }
                    for (const [i, bar] of [...msg.querySelectorAll(".wave-bar")].entries()) {
                        const b = bar.getBoundingClientRect();
                        if (b.left < track.left - slack || b.right > track.right + slack
                            || b.top < track.top - slack || b.bottom > track.bottom + slack) {
                            issues.push(`turn ${id} bar ${i} escapes wave-bars`);
                        }
                    }
                }
                const root = document.documentElement;
                const chat = document.getElementById("chat");
                if (root.scrollWidth > root.clientWidth) {
                    issues.push(`page horizontal overflow: ${root.scrollWidth} > ${root.clientWidth}`);
                }
                if (chat && chat.scrollWidth > chat.clientWidth) {
                    issues.push(`chat horizontal overflow: ${chat.scrollWidth} > ${chat.clientWidth}`);
                }
                return issues;
            }"""
        ),
    )
    assert issues == [], f"layout/label failure at {width}px ({phase}): {issues}"


@pytest.mark.parametrize("width", PHONE_WIDTHS)
def test_paused_seek_and_scrub_to_end_never_auto_advance(app: AppHarness, width: int) -> None:
    """Paused keyboard End, tap 100%, drag-scrub to 100%, and same-tick pause+End never auto-advance;
    explicitly resuming Play after a paused seek still auto-advances cleanly.
    """
    turns = [
        _turn(1, "user", "First voice clip", duration_ms=4000),
        _turn(2, "assistant", "Second voice clip", duration_ms=500),
    ]
    _route_audio(app, {1: 4.0, 2: 0.5})
    _install_recorders(app)
    _open_session(app, turns, width)

    page = app.page
    msg1 = _msg(app, 1)
    bars1 = msg1.locator(".wave-bars")

    # Play clip 1 briefly, then pause it.
    msg1.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    msg1.locator(".play-button").click()
    page.wait_for_function("() => document.querySelector('audio[hidden]').paused", timeout=8_000)

    # 1. Keyboard End while paused must stay paused at 100% without auto-advancing or recording receipt.
    bars1.focus()
    page.keyboard.press("End")
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && Number.isFinite(a.duration) && a.currentTime >= a.duration - 0.05 && !a.seeking; }",
        timeout=8_000,
    )
    page.wait_for_timeout(300)
    assert _played_runs(app) == [1], f"paused End auto-advanced: {_played_runs(app)}"
    assert page.evaluate("() => document.querySelector('audio[hidden]').paused") is True
    assert page.evaluate("() => window.__completedReceipts") == []
    assert int(bars1.get_attribute("aria-valuenow") or "0") >= 95
    expect(msg1.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")

    # 2. Tap 50% then tap right edge (100%) while paused.
    _tap_wave(bars1, 0.50)
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.paused && !a.seeking && a.currentTime >= 1.5 && a.currentTime <= 2.5; }",
        timeout=8_000,
    )
    _tap_wave(bars1, 1.0)
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.seeking && a.currentTime >= a.duration - 0.15; }",
        timeout=8_000,
    )
    page.wait_for_timeout(300)
    assert _played_runs(app) == [1], f"paused tap-to-end auto-advanced: {_played_runs(app)}"
    assert page.evaluate("() => document.querySelector('audio[hidden]').paused") is True
    assert page.evaluate("() => window.__completedReceipts") == []

    # 3. Tap 30% then drag-scrub past the right edge (100%) and release while paused.
    _tap_wave(bars1, 0.30)
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.paused && !a.seeking && a.currentTime <= 1.6; }",
        timeout=8_000,
    )
    box = _wave_box(bars1)
    y = box["y"] + box["height"] / 2
    page.mouse.move(box["x"] + box["width"] * 0.3, y)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] + 40, y, steps=5)
    page.mouse.up()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.seeking && a.currentTime >= a.duration - 0.05; }",
        timeout=8_000,
    )
    page.wait_for_timeout(300)
    assert _played_runs(app) == [1], f"paused drag-to-100% auto-advanced: {_played_runs(app)}"
    assert page.evaluate("() => document.querySelector('audio[hidden]').paused") is True
    assert page.evaluate("() => window.__completedReceipts") == []

    # 4. Same-tick audio.pause() + keyboard End before async pause event fires.
    _tap_wave(bars1, 0.40)
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.paused && !a.seeking && a.currentTime <= 2.0; }",
        timeout=8_000,
    )
    msg1.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime >= 1.2; }",
        timeout=8_000,
    )
    page.evaluate(
        """() => {
            const a = document.querySelector("audio[hidden]");
            const bars = document.querySelector('#chat .msg[data-turn-id="1"] .wave-bars');
            a.pause();
            bars.dispatchEvent(new KeyboardEvent("keydown", { key: "End", bubbles: true, cancelable: true }));
        }"""
    )
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.seeking && a.currentTime >= a.duration - 0.05; }",
        timeout=8_000,
    )
    page.wait_for_timeout(300)
    assert _played_runs(app) == [1], f"same-tick pause+End auto-advanced: {_played_runs(app)}"
    assert page.evaluate("() => document.querySelector('audio[hidden]').paused") is True
    assert page.evaluate("() => window.__completedReceipts") == []
    _assert_containment(page, width, "after-paused-seeks")

    # 5. Explicitly clicking Play after a paused seek to 85% resumes and DOES auto-advance to clip 2.
    _tap_wave(bars1, 0.85)
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.paused && !a.seeking && a.currentTime >= 3.0 && a.currentTime <= 3.7; }",
        timeout=8_000,
    )
    msg1.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/2/audio'); }",
        timeout=8_000,
    )
    assert _played_runs(app) == [1, 2], f"resumed clip after paused seek failed to auto-advance: {_played_runs(app)}"
    _assert_single_audio_element(app)
    _expect_reset_idle(msg1)
    _expect_reset_idle(_msg(app, 2))


@pytest.mark.parametrize("width", PHONE_WIDTHS)
def test_seek_playing_and_unstarted_near_end_auto_advances_with_containment(
    app: AppHarness, width: int
) -> None:
    """Seeking a playing clip near the end (and tapping an unstarted clip near the end)
    auto-advances cleanly to the next consecutive voice message with zero phone overflow.
    """
    turns = [
        _turn(1, "user", "Long first clip", duration_ms=4000),
        _turn(2, "assistant", "Second clip", duration_ms=800),
        _turn(3, "user", "Text barrier", has_audio=False),
        _turn(4, "user", "Unstarted long clip", duration_ms=4000),
        _turn(5, "assistant", "Follow-up after unstarted", duration_ms=500),
    ]
    _route_audio(app, {1: 4.0, 2: 0.8, 4: 4.0, 5: 0.5})
    _install_recorders(app)
    _open_session(app, turns, width)

    page = app.page
    msg1, msg2, msg4, msg5 = _msg(app, 1), _msg(app, 2), _msg(app, 4), _msg(app, 5)
    _assert_containment(page, width, "initial")

    # 1. Play clip 1, tap-seek to 90% (~3.6s), verify auto-advance into clip 2 and clean UI reset.
    msg1.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    _tap_wave(msg1.locator(".wave-bars"), 0.90)

    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.src.includes('/turns/2/audio'); }",
        timeout=8_000,
    )
    expect(msg2.locator(".play-button")).to_have_attribute("aria-label", "Pause message audio")
    _expect_reset_idle(msg1)
    _assert_containment(page, width, "playing-clip-2-after-seek-advance")

    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/2/audio'); }",
        timeout=8_000,
    )
    page.wait_for_timeout(250)
    assert _played_runs(app) == [1, 2], f"unexpected runs after playing seek: {_played_runs(app)}"
    _expect_reset_idle(msg2)

    # 2. Tap-seek UNSTARTED clip 4 at 90% (~3.6s) -> plays from ~3.6s and auto-advances to clip 5.
    _tap_wave(msg4.locator(".wave-bars"), 0.90)
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/5/audio'); }",
        timeout=8_000,
    )
    assert _played_runs(app) == [1, 2, 4, 5], (
        f"unstarted clip tapped near end did not auto-advance to clip 5: {_played_runs(app)}"
    )
    _assert_single_audio_element(app)
    _expect_reset_idle(msg4)
    _expect_reset_idle(msg5)
    _assert_containment(page, width, "after-unstarted-seek-advance")


@pytest.mark.parametrize("width", PHONE_WIDTHS)
def test_drag_scrub_playing_release_mid_track_resumes_and_auto_advances(
    app: AppHarness, width: int
) -> None:
    """Drag-scrubbing a playing message and releasing mid-track keeps playing and
    auto-advances at natural end, while preserving autoAdvanceEnabled=false opt-out.
    """
    turns = [
        _turn(1, "user", "Scrub me", duration_ms=1500),
        _turn(2, "assistant", "Next after scrub", duration_ms=500),
        _turn(3, "assistant", "Divider text", has_audio=False),
        _turn(4, "assistant", "Single-clip opt-out", duration_ms=1500),
        _turn(5, "assistant", "Must not play", duration_ms=500),
    ]
    _route_audio(app, {1: 1.5, 2: 0.5, 4: 1.5, 5: 0.5})
    _install_recorders(app)
    _open_session(app, turns, width)

    page = app.page
    msg1, msg2, msg4, msg5 = _msg(app, 1), _msg(app, 2), _msg(app, 4), _msg(app, 5)
    bars1 = msg1.locator(".wave-bars")

    # 1. Normal playing clip: drag-scrub 20% -> 55% -> 65%, release, finish -> auto-advances to clip 2.
    msg1.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    box = _wave_box(bars1)
    y = box["y"] + box["height"] / 2
    page.mouse.move(box["x"] + box["width"] * 0.20, y)
    page.mouse.down()
    expect(bars1).to_have_attribute("data-scrubbing", "true")
    page.mouse.move(box["x"] + box["width"] * 0.55, y, steps=4)
    _assert_containment(page, width, "mid-drag-scrub")
    page.mouse.move(box["x"] + box["width"] * 0.65, y, steps=3)
    page.mouse.up()
    expect(bars1).not_to_have_attribute("data-scrubbing", "true")

    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/2/audio'); }",
        timeout=8_000,
    )
    assert _played_runs(app) == [1, 2], f"drag-scrub release did not auto-advance: {_played_runs(app)}"
    _assert_single_audio_element(app)
    _expect_reset_idle(msg1)
    _expect_reset_idle(msg2)

    # 2. Single-clip playMessage({ autoAdvanceEnabled: false }): drag-scrub preserves opt-out.
    started = page.evaluate(
        """() => window.Companion.playMessage(
            document.querySelector('#chat .msg[data-turn-id="4"]'),
            { autoAdvanceEnabled: false }
        )"""
    )
    assert started is True
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.src.includes('/turns/4/audio') && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    bars4 = msg4.locator(".wave-bars")
    box4 = _wave_box(bars4)
    y4 = box4["y"] + box4["height"] / 2
    page.mouse.move(box4["x"] + box4["width"] * 0.20, y4)
    page.mouse.down()
    page.mouse.move(box4["x"] + box4["width"] * 0.70, y4, steps=4)
    page.mouse.up()

    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/4/audio'); }",
        timeout=8_000,
    )
    page.wait_for_timeout(300)
    assert _played_runs(app) == [1, 2, 4], (
        f"drag-scrub lost autoAdvanceEnabled=false opt-out: {_played_runs(app)}"
    )
    _expect_reset_idle(msg4)
    _expect_reset_idle(msg5)


def test_tap_different_clip_blocks_old_auto_advance_and_session_events_clean_listeners(
    app: AppHarness,
) -> None:
    """Tapping clip 3 while clip 1 plays never auto-advances clip 1 -> clip 2 (even if
    clip 1 dispatches ended synchronously on pause), plays clip 3 and advances to clip 4;
    therapy:session-new/deleted while a seek is awaitingLoad clears readiness listeners
    and restores pending progress.
    """
    turns = [
        _turn(1, "user", "Clip 1", duration_ms=1500),
        _turn(2, "assistant", "Clip 2 skipped", duration_ms=600),
        _turn(3, "user", "Clip 3 target", duration_ms=4000),
        _turn(4, "assistant", "Clip 4 follow-up", duration_ms=500),
        _turn(5, "assistant", "Barrier", has_audio=False),
        _turn(6, "user", "Held clip", duration_ms=4000),
    ]
    held: list[Route] = []
    bodies = {tid: _make_wav(dur) for tid, dur in {1: 1.5, 2: 0.6, 3: 4.0, 4: 0.5}.items()}

    def handle(route: Route) -> None:
        url = route.request.url
        if "/turns/6/audio" in url:
            held.append(route)
            return
        for tid, body in bodies.items():
            if f"/turns/{tid}/audio" in url:
                _serve_ranged(route, body)
                return
        route.fulfill(status=404, content_type="text/plain", body="missing")

    app.page.route(f"**/api/sessions/{SESSION}/turns/*/audio", handle)
    _install_recorders(app)
    _open_session(app, turns, 390)

    page = app.page
    msg1, msg3, msg4, msg6 = _msg(app, 1), _msg(app, 3), _msg(app, 4), _msg(app, 6)

    msg1.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    # Simulate a hostile synchronous `ended` firing when clip 1 is paused during seekAudio.
    page.evaluate(
        """() => {
            const a = document.querySelector("audio[hidden]");
            const origPause = a.pause.bind(a);
            let armed = true;
            a.pause = function () {
                if (armed && a.currentSrc.includes("/turns/1/audio")) {
                    armed = false;
                    Object.defineProperty(a, "ended", { configurable: true, get: () => true });
                    a.dispatchEvent(new Event("ended"));
                    delete a.ended;
                }
                return origPause();
            };
        }"""
    )

    _tap_wave(msg3.locator(".wave-bars"), 0.90)
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/4/audio'); }",
        timeout=8_000,
    )
    assert _played_runs(app) == [1, 3, 4], (
        f"clip 1 leaked auto-advance into clip 2 or clip 3 failed to advance: {_played_runs(app)}"
    )
    _expect_reset_idle(msg3)
    _expect_reset_idle(msg4)

    # Also verify an unstarted clip tapped via seekAudio captures `selection.container`:
    # reparenting clip 3 + clip 4 together into a different connected container blocks auto-advance.
    page.evaluate("() => { window.__playbackLog = []; }")
    _tap_wave(msg3.locator(".wave-bars"), 0.85)
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.src.includes('/turns/3/audio') && a.currentTime >= 3.0; }",
        timeout=8_000,
    )
    page.evaluate(
        """() => {
            const other = document.createElement("div");
            other.id = "moved-voice-container";
            other.hidden = true;
            document.body.appendChild(other);
            const m3 = document.querySelector('#chat .msg[data-turn-id="3"]');
            const m4 = document.querySelector('#chat .msg[data-turn-id="4"]');
            other.append(m3, m4);
        }"""
    )
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/3/audio'); }",
        timeout=8_000,
    )
    page.wait_for_timeout(300)
    assert _played_runs(app) == [3], (
        f"unstarted seekAudio did not record selection.container and auto-advanced outside #chat: {_played_runs(app)}"
    )

    # Track readiness listeners while cancelling a held seek via session-new and session-deleted.
    page.evaluate(
        """() => {
            const a = document.querySelector("audio[hidden]");
            window.__listenerDelta = 0;
            const origAdd = a.addEventListener.bind(a);
            const origRem = a.removeEventListener.bind(a);
            a.addEventListener = (type, fn, opts) => {
                if (["loadeddata", "canplay", "seeked", "error", "abort"].includes(type)) window.__listenerDelta += 1;
                return origAdd(type, fn, opts);
            };
            a.removeEventListener = (type, fn, opts) => {
                if (["loadeddata", "canplay", "seeked", "error", "abort"].includes(type)) window.__listenerDelta -= 1;
                return origRem(type, fn, opts);
            };
        }"""
    )
    bars6 = msg6.locator(".wave-bars")
    try:
        # Run session-deleted first while the message remains mounted in #chat, then session-new
        # (which triggers switchConversation({ newSession: true }) and clears #chat).
        for event_name, detail, expect_mounted in [
            ("therapy:session-deleted", {"sessionId": SESSION}, True),
            ("therapy:session-new", {}, False),
        ]:
            _tap_wave(bars6, 0.80)
            page.wait_for_function("() => window.__listenerDelta > 0", timeout=5_000)
            assert int(bars6.get_attribute("aria-valuenow") or "0") >= 70
            snapshot = cast(
                dict[str, object],
                page.evaluate(
                    """([name, det]) => {
                        const bars = document.querySelector('#chat .msg[data-turn-id="6"] .wave-bars');
                        document.dispatchEvent(new CustomEvent(name, { detail: det }));
                        const a = document.querySelector("audio[hidden]");
                        return {
                            delta: window.__listenerDelta,
                            paused: a ? a.paused : true,
                            srcAttr: a ? a.getAttribute("src") : null,
                            ariaNow: bars ? bars.getAttribute("aria-valuenow") : null,
                            connected: bars ? bars.isConnected : false,
                        };
                    }""",
                    [event_name, detail],
                ),
            )
            assert snapshot["delta"] == 0, f"{event_name} leaked seek readiness listeners: {snapshot}"
            assert snapshot["paused"] is True, f"{event_name} left audio unpaused: {snapshot}"
            assert snapshot["srcAttr"] is None, f"{event_name} did not clear pending src: {snapshot}"
            if expect_mounted or snapshot["connected"]:
                assert snapshot["ariaNow"] == "0", (
                    f"{event_name} did not restore pending progress to 0: {snapshot}"
                )
    finally:
        for route in held:
            try:
                route.abort()
            except Exception:
                pass


def test_paused_seek_during_stalled_buffering_stays_paused_after_bytes_arrive(
    app: AppHarness,
) -> None:
    """Pausing a clip while buffering (HAVE_NOTHING on Chromium & WebKit, plus mid-seek
    stalled HTTP 206 range at HAVE_METADATA on Chromium) and tapping the same waveform
    must preserve paused intent and remain paused once bytes arrive.
    """
    turns = [
        _turn(1, "user", "Initial stalled clip", duration_ms=10_000),
        _turn(2, "assistant", "Long ranged clip", duration_ms=120_000),
    ]
    wav1 = _make_wav(10.0)
    wav2 = _make_wav(120.0)
    held1: list[Route] = []
    held2: list[Route] = []
    released1 = False
    released2 = False

    def handle(route: Route) -> None:
        url = route.request.url
        if "/turns/1/audio" in url:
            if released1:
                _serve_ranged(route, wav1)
                return
            held1.append(route)
            return
        if "/turns/2/audio" in url:
            if released2:
                _serve_ranged(route, wav2)
                return
            rng = route.request.headers.get("range", "")
            if not rng or rng.startswith("bytes=0-"):
                end = min(327_679, len(wav2) - 1)
                route.fulfill(
                    status=206,
                    content_type="audio/wav",
                    headers={
                        "Accept-Ranges": "bytes",
                        "Content-Range": f"bytes 0-{end}/{len(wav2)}",
                        "Content-Length": str(end + 1),
                    },
                    body=wav2[: end + 1],
                )
                return
            spec = rng.strip().removeprefix("bytes=")
            first, _, last = spec.partition("-")
            start = int(first) if first else 0
            req_end = int(last) if last else len(wav2) - 1
            if start < 500_000:
                end = min(req_end, start + 65_535, len(wav2) - 1)
                chunk = wav2[start : end + 1]
                route.fulfill(
                    status=206,
                    content_type="audio/wav",
                    headers={
                        "Accept-Ranges": "bytes",
                        "Content-Range": f"bytes {start}-{end}/{len(wav2)}",
                        "Content-Length": str(len(chunk)),
                    },
                    body=chunk,
                )
                return
            held2.append(route)
            return
        route.fulfill(status=404, content_type="text/plain", body="missing")

    app.page.route(f"**/api/sessions/{SESSION}/turns/*/audio", handle)
    _install_recorders(app)
    _open_session(app, turns, 390)

    page = app.page
    msg1, msg2 = _msg(app, 1), _msg(app, 2)
    bars1, bars2 = msg1.locator(".wave-bars"), msg2.locator(".wave-bars")

    try:
        # 1. Both Chromium & WebKit: pause clip 1 while initial load is stalled (HAVE_NOTHING),
        # then tap clip 1 at 45% -> once bytes arrive, seek to ~4.5s and STAY PAUSED.
        msg1.locator(".play-button").click()
        for _ in range(60):
            if held1:
                break
            page.wait_for_timeout(50)
        assert held1, "expected initial clip 1 request to be held"
        assert page.evaluate(
            "() => { const a = document.querySelector('audio[hidden]'); return Boolean(a && a.readyState <= HTMLMediaElement.HAVE_METADATA); }"
        ) is True

        msg1.locator(".play-button").click()
        page.wait_for_function("() => document.querySelector('audio[hidden]').paused", timeout=8_000)
        expect(msg1.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")
        play_calls_before_1 = cast(int, page.evaluate("() => window.__playbackLog.length"))

        _tap_wave(bars1, 0.45)

        released1 = True
        while held1:
            route = held1.pop(0)
            try:
                _serve_ranged(route, wav1)
            except Exception:
                pass

        page.wait_for_function(
            """() => {
                const a = document.querySelector('audio[hidden]');
                return a && !a.seeking && a.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA
                    && a.currentTime >= 3.6 && a.currentTime <= 5.4;
            }""",
            timeout=8_000,
        )
        page.wait_for_timeout(300)
        state1 = cast(
            dict[str, object],
            page.evaluate(
                """() => {
                    const a = document.querySelector('audio[hidden]');
                    return {
                        paused: a.paused,
                        ended: a.ended,
                        currentTime: a.currentTime,
                        readyState: a.readyState,
                        playCalls: window.__playbackLog.length,
                    };
                }"""
            ),
        )
        assert state1["paused"] is True, f"paused seek while loading auto-played: {state1}"
        assert state1["playCalls"] == play_calls_before_1, (
            f"paused seek while loading called audio.play(): {state1} (before={play_calls_before_1})"
        )
        assert 3.6 <= cast(float, state1["currentTime"]) <= 5.4, state1
        expect(msg1.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")
        aria1 = int(bars1.get_attribute("aria-valuenow") or "0")
        assert 36 <= aria1 <= 54, f"unexpected waveform aria-valuenow after paused load seek: {aria1}"

        # Explicitly pressing Play afterward resumes from the sought offset (~4.5s).
        msg1.locator(".play-button").click()
        page.wait_for_function(
            "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime >= 3.6; }",
            timeout=8_000,
        )
        msg1.locator(".play-button").click()
        page.wait_for_function("() => document.querySelector('audio[hidden]').paused", timeout=8_000)

        # 2. Chromium HTTP 206 range-request stall after loadeddata (readyState drops back to HAVE_METADATA).
        browser = page.context.browser
        if browser is not None and browser.browser_type.name == "chromium":
            msg2.locator(".play-button").click()
            page.wait_for_function(
                "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.src.includes('/turns/2/audio') && a.currentTime > 0.05; }",
                timeout=8_000,
            )
            _tap_wave(bars2, 0.90)
            for _ in range(100):
                stalled = page.evaluate(
                    "() => { const a = document.querySelector('audio[hidden]'); return Boolean(a && a.seeking && a.readyState === HTMLMediaElement.HAVE_METADATA); }"
                )
                if held2 and stalled:
                    break
                page.wait_for_timeout(50)
            assert held2, "expected Chromium 90% seek byte range to be held"
            assert page.evaluate(
                "() => { const a = document.querySelector('audio[hidden]'); return Boolean(a && a.seeking && a.readyState === HTMLMediaElement.HAVE_METADATA); }"
            ) is True

            msg2.locator(".play-button").click()
            page.wait_for_function("() => document.querySelector('audio[hidden]').paused", timeout=8_000)
            expect(msg2.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")
            play_calls_before_2 = cast(int, page.evaluate("() => window.__playbackLog.length"))

            _tap_wave(bars2, 0.45)

            released2 = True
            while held2:
                route = held2.pop(0)
                try:
                    _serve_ranged(route, wav2)
                except Exception:
                    pass

            page.wait_for_function(
                """() => {
                    const a = document.querySelector('audio[hidden]');
                    return a && !a.seeking && a.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA
                        && a.currentTime >= 46.0 && a.currentTime <= 62.0;
                }""",
                timeout=8_000,
            )
            page.wait_for_timeout(350)
            state2 = cast(
                dict[str, object],
                page.evaluate(
                    """() => {
                        const a = document.querySelector('audio[hidden]');
                        return {
                            paused: a.paused,
                            ended: a.ended,
                            currentTime: a.currentTime,
                            readyState: a.readyState,
                            playCalls: window.__playbackLog.length,
                        };
                    }"""
                ),
            )
            assert state2["paused"] is True, f"paused seek while HAVE_METADATA range buffering auto-played: {state2}"
            assert state2["playCalls"] == play_calls_before_2, (
                f"paused seek while HAVE_METADATA buffering called audio.play(): {state2} (before={play_calls_before_2})"
            )
            assert 46.0 <= cast(float, state2["currentTime"]) <= 62.0, state2
            expect(msg2.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")
            aria2 = int(bars2.get_attribute("aria-valuenow") or "0")
            assert 38 <= aria2 <= 52, f"unexpected waveform aria-valuenow after HAVE_METADATA paused seek: {aria2}"

            msg2.locator(".play-button").click()
            page.wait_for_function(
                "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime >= 46.0; }",
                timeout=8_000,
            )
            expect(msg2.locator(".play-button")).to_have_attribute("aria-label", "Pause message audio")
    finally:
        released1 = True
        released2 = True
        for route in (*held1, *held2):
            try:
                route.abort()
            except Exception:
                pass


def test_active_drag_through_clip_end_defers_auto_advance_and_resolves_cleanly(
    app: AppHarness,
) -> None:
    """Holding a drag/scrub through natural end must not start clip 2 mid-drag;
    releasing mid-track plays clip 1 smoothly and auto-advances at its later end,
    pointercancel resolves deferred end without sticking, and releasing at 100% completes cleanly.
    """
    turns = [
        _turn(1, "user", "Drag release mid", duration_ms=700),
        _turn(2, "assistant", "Next after mid", duration_ms=400),
        _turn(3, "assistant", "Barrier 1", has_audio=False),
        _turn(4, "user", "Drag pointercancel", duration_ms=700),
        _turn(5, "assistant", "Next after cancel", duration_ms=400),
        _turn(6, "assistant", "Barrier 2", has_audio=False),
        _turn(7, "user", "Drag release end", duration_ms=700),
        _turn(8, "assistant", "Next after end", duration_ms=400),
    ]
    _route_audio(app, {1: 0.7, 2: 0.4, 4: 0.7, 5: 0.4, 7: 0.7, 8: 0.4})
    _install_recorders(app)
    _open_session(app, turns, 390)

    page = app.page
    msg1, msg2 = _msg(app, 1), _msg(app, 2)
    msg4, msg5 = _msg(app, 4), _msg(app, 5)
    msg7, msg8 = _msg(app, 7), _msg(app, 8)

    # 1. Hold pointer drag at 50% across natural end of clip 1, then release at 50%.
    bars1 = msg1.locator(".wave-bars")
    msg1.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    box1 = _wave_box(bars1)
    y1 = box1["y"] + box1["height"] / 2
    page.mouse.move(box1["x"] + box1["width"] * 0.20, y1)
    page.mouse.down()
    expect(bars1).to_have_attribute("data-scrubbing", "true")
    page.mouse.move(box1["x"] + box1["width"] * 0.50, y1, steps=4)

    # Wait for clip 1 to hit natural end (or wrongly advance to clip 2) while drag is still held.
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && ((a.ended && a.src.includes('/turns/1/audio')) || a.src.includes('/turns/2/audio')); }",
        timeout=8_000,
    )
    page.wait_for_timeout(250)
    assert _played_runs(app) == [1], f"auto-advance interrupted active drag: {_played_runs(app)}"
    expect(bars1).to_have_attribute("data-scrubbing", "true")
    held_val = int(bars1.get_attribute("aria-valuenow") or "0")
    assert 42 <= held_val <= 58, f"drag position was clobbered at clip end: {held_val}"
    expect(msg2.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")

    # Release at 50%: clip 1 resumes playing from ~50% without flip-flopping through clip 2,
    # then auto-advances once to clip 2 when clip 1 finishes.
    log_len_before_release = cast(int, page.evaluate("() => window.__playbackLog.length"))
    page.mouse.up()
    expect(bars1).not_to_have_attribute("data-scrubbing", "true")
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/2/audio'); }",
        timeout=8_000,
    )
    assert _played_runs(app) == [1, 2], (
        f"releasing drag after end flip-flopped or failed to advance: {_played_runs(app)}"
    )
    after_release = cast(
        list[dict[str, object]],
        page.evaluate("(n) => window.__playbackLog.slice(n)", log_len_before_release),
    )
    assert len(after_release) >= 2, f"expected clip 1 resume then clip 2 advance: {after_release}"
    assert "/turns/1/audio" in str(after_release[0]["src"]), (
        f"release at 50% skipped resuming clip 1: {after_release}"
    )
    resumed_at = cast(float, after_release[0]["currentTimeAtCall"])
    assert 0.18 <= resumed_at <= 0.55, f"clip 1 did not resume near 50% (0.35s): {after_release}"
    assert "/turns/2/audio" in str(after_release[-1]["src"]), (
        f"clip 1 did not auto-advance to clip 2 after resumed playback: {after_release}"
    )
    _expect_reset_idle(msg1)
    _expect_reset_idle(msg2)

    # 2. Hold drag across natural end of clip 4, then cancel via pointercancel -> advances once, not stuck.
    bars4 = msg4.locator(".wave-bars")
    msg4.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.src.includes('/turns/4/audio') && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    page.evaluate(
        """() => {
            const el = document.querySelector('#chat .msg[data-turn-id="4"] .wave-bars');
            const r = el.getBoundingClientRect();
            el.dispatchEvent(new PointerEvent('pointerdown', {
                bubbles: true, pointerId: 41, pointerType: 'mouse', button: 0,
                clientX: r.left + r.width * 0.25, clientY: r.top + r.height / 2,
            }));
            window.dispatchEvent(new PointerEvent('pointermove', {
                bubbles: true, pointerId: 41, pointerType: 'mouse',
                clientX: r.left + r.width * 0.55, clientY: r.top + r.height / 2,
            }));
        }"""
    )
    expect(bars4).to_have_attribute("data-scrubbing", "true")
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/4/audio'); }",
        timeout=8_000,
    )
    page.wait_for_timeout(200)
    assert _played_runs(app) == [1, 2, 4], f"clip 5 started before pointercancel: {_played_runs(app)}"

    page.evaluate(
        """() => {
            const el = document.querySelector('#chat .msg[data-turn-id="4"] .wave-bars');
            el.dispatchEvent(new PointerEvent('pointercancel', {
                bubbles: true, pointerId: 41, pointerType: 'mouse',
            }));
        }"""
    )
    expect(bars4).not_to_have_attribute("data-scrubbing", "true")
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/5/audio'); }",
        timeout=8_000,
    )
    assert _played_runs(app) == [1, 2, 4, 5], f"pointercancel left ended stuck: {_played_runs(app)}"
    _expect_reset_idle(msg4)
    _expect_reset_idle(msg5)

    # 3. Hold drag at 100% across natural end of clip 7, then release at 100% -> completes cleanly.
    bars7 = msg7.locator(".wave-bars")
    msg7.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.src.includes('/turns/7/audio') && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    box7 = _wave_box(bars7)
    y7 = box7["y"] + box7["height"] / 2
    page.mouse.move(box7["x"] + box7["width"] * 0.25, y7)
    page.mouse.down()
    page.mouse.move(box7["x"] + box7["width"] + 30, y7, steps=4)
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/7/audio'); }",
        timeout=8_000,
    )
    page.wait_for_timeout(200)
    assert _played_runs(app) == [1, 2, 4, 5, 7], f"clip 8 started during 100% drag hold: {_played_runs(app)}"

    page.mouse.up()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/8/audio'); }",
        timeout=8_000,
    )
    assert _played_runs(app) == [1, 2, 4, 5, 7, 8], (
        f"releasing 100% drag after natural end did not complete cleanly: {_played_runs(app)}"
    )
    _expect_reset_idle(msg7)
    _expect_reset_idle(msg8)
    _assert_single_audio_element(app)


def test_play_after_paused_end_seek_preserves_auto_advance_opt_out(app: AppHarness) -> None:
    """Replaying a clip after pause + End must preserve playMessage({ autoAdvanceEnabled: false })
    opt-out while still restoring auto-advance for normal clips that had autoAdvanceEnabled=true.
    """
    turns = [
        _turn(1, "assistant", "Opt-out clip", duration_ms=1000),
        _turn(2, "assistant", "Must not play", duration_ms=500),
        _turn(3, "assistant", "Barrier", has_audio=False),
        _turn(4, "user", "Normal clip", duration_ms=1000),
        _turn(5, "assistant", "Should auto-advance", duration_ms=500),
    ]
    _route_audio(app, {1: 1.0, 2: 0.5, 4: 1.0, 5: 0.5})
    _install_recorders(app)
    _open_session(app, turns, 390)

    page = app.page
    msg1, msg2 = _msg(app, 1), _msg(app, 2)
    msg4, msg5 = _msg(app, 4), _msg(app, 5)

    # Satisfy strict autoplay gesture before programmatic playMessage().
    page.locator("body").click(position={"x": 10, "y": 10})

    # 1. Start clip 1 with autoAdvanceEnabled: false -> pause -> End -> Play -> must NOT advance to clip 2.
    started = page.evaluate(
        """() => window.Companion.playMessage(
            document.querySelector('#chat .msg[data-turn-id="1"]'),
            { autoAdvanceEnabled: false }
        )"""
    )
    assert started is True
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    msg1.locator(".play-button").click()
    page.wait_for_function("() => document.querySelector('audio[hidden]').paused", timeout=8_000)

    bars1 = msg1.locator(".wave-bars")
    bars1.focus()
    page.keyboard.press("End")
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && !a.seeking; }",
        timeout=8_000,
    )
    page.wait_for_timeout(200)
    assert _played_runs(app) == [1]

    # Press Play to replay clip 1 from the ended state.
    msg1.locator(".play-button").click()
    page.wait_for_function(
        """() => {
            const a = document.querySelector('audio[hidden]');
            return window.__playbackLog.length >= 2 && a && (
                (a.ended && a.src.includes('/turns/1/audio'))
                || a.src.includes('/turns/2/audio')
            );
        }""",
        timeout=8_000,
    )
    page.wait_for_timeout(300)
    assert _played_runs(app) == [1], (
        f"Play after paused End seek lost autoAdvanceEnabled=false opt-out: {_played_runs(app)}"
    )
    _expect_reset_idle(msg1)
    _expect_reset_idle(msg2)

    # 2. Normal clip (autoAdvanceEnabled: true) -> pause -> End -> Play -> MUST still auto-advance to clip 5.
    msg4.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.src.includes('/turns/4/audio') && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    msg4.locator(".play-button").click()
    page.wait_for_function("() => document.querySelector('audio[hidden]').paused", timeout=8_000)
    bars4 = msg4.locator(".wave-bars")
    bars4.focus()
    page.keyboard.press("End")
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && !a.seeking; }",
        timeout=8_000,
    )
    msg4.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/5/audio'); }",
        timeout=8_000,
    )
    assert _played_runs(app) == [1, 4, 5], (
        f"normal clip after paused End seek failed to restore auto-advance: {_played_runs(app)}"
    )
    _expect_reset_idle(msg4)
    _expect_reset_idle(msg5)


def test_replacing_stalled_seek_restores_previous_waveform_progress(app: AppHarness) -> None:
    """Tapping clip 1 at 80% while stalled and then switching to clip 2 (by waveform tap
    or Play button) must restore clip 1's waveform to its prior (0%) progress.
    """
    turns = [
        _turn(1, "user", "Stalled clip 1", duration_ms=20_000),
        _turn(2, "assistant", "Ready clip 2", duration_ms=1500),
        _turn(3, "user", "Stalled clip 3", duration_ms=20_000),
        _turn(4, "assistant", "Ready clip 4", duration_ms=1500),
    ]
    wav_ready = _make_wav(1.5)
    held: list[Route] = []

    def handle(route: Route) -> None:
        url = route.request.url
        if "/turns/1/audio" in url or "/turns/3/audio" in url:
            held.append(route)
            return
        if "/turns/2/audio" in url or "/turns/4/audio" in url:
            _serve_ranged(route, wav_ready)
            return
        route.fulfill(status=404, content_type="text/plain", body="missing")

    app.page.route(f"**/api/sessions/{SESSION}/turns/*/audio", handle)
    _install_recorders(app)
    _open_session(app, turns, 390)

    page = app.page
    msg1, msg2 = _msg(app, 1), _msg(app, 2)
    msg3, msg4 = _msg(app, 3), _msg(app, 4)
    bars1, bars2 = msg1.locator(".wave-bars"), msg2.locator(".wave-bars")
    bars3 = msg3.locator(".wave-bars")

    try:
        # 1. Tap stalled clip 1 at 80%, then tap clip 2's waveform at 50% before clip 1 loads.
        _tap_wave(bars1, 0.80)
        assert int(bars1.get_attribute("aria-valuenow") or "0") >= 72
        assert msg1.locator(".wave-bar.played").count() >= 28
        for _ in range(40):
            if held:
                break
            page.wait_for_timeout(50)

        _tap_wave(bars2, 0.50)
        expect(bars1).to_have_attribute("aria-valuenow", "0")
        expect(msg1.locator(".wave-bar.played")).to_have_count(0)
        expect(msg1.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")

        page.wait_for_function(
            """() => {
                const a = document.querySelector('audio[hidden]');
                return a && !a.paused && !a.seeking && a.src.includes('/turns/2/audio') && a.currentTime >= 0.55;
            }""",
            timeout=8_000,
        )
        expect(bars1).to_have_attribute("aria-valuenow", "0")
        expect(msg1.locator(".wave-bar.played")).to_have_count(0)

        # 2. Tap stalled clip 3 at 80%, then click clip 4's Play button before clip 3 loads.
        held_before = len(held)
        _tap_wave(bars3, 0.80)
        assert int(bars3.get_attribute("aria-valuenow") or "0") >= 72
        for _ in range(40):
            if len(held) > held_before:
                break
            page.wait_for_timeout(50)

        msg4.locator(".play-button").click()
        expect(bars3).to_have_attribute("aria-valuenow", "0")
        expect(msg3.locator(".wave-bar.played")).to_have_count(0)
        expect(msg3.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")

        page.wait_for_function(
            """() => {
                const a = document.querySelector('audio[hidden]');
                return a && !a.paused && a.src.includes('/turns/4/audio') && a.currentTime > 0.05;
            }""",
            timeout=8_000,
        )
        expect(bars3).to_have_attribute("aria-valuenow", "0")
        expect(msg3.locator(".wave-bar.played")).to_have_count(0)
    finally:
        for route in held:
            try:
                route.abort()
            except Exception:
                pass


def test_play_before_buffered_bytes_arrive_preserves_pending_paused_seek(
    app: AppHarness,
) -> None:
    """Pausing while buffering, tapping 65% to arm a pending paused seek, and pressing Play
    before bytes arrive must resume from ~65% (~6.5s) instead of restarting at 0s, while
    keeping normal auto-advance and preserving autoAdvanceEnabled=false opt-out.
    """
    turns = [
        _turn(1, "user", "Stalled normal clip", duration_ms=10_000),
        _turn(2, "assistant", "Next normal clip", duration_ms=500),
        _turn(3, "assistant", "Barrier", has_audio=False),
        _turn(4, "assistant", "Stalled opt-out clip", duration_ms=10_000),
        _turn(5, "assistant", "Must not auto-advance", duration_ms=500),
        _turn(6, "assistant", "Barrier 2", has_audio=False),
        _turn(7, "user", "Stalled auto-advance clip", duration_ms=10_000),
        _turn(8, "assistant", "Auto-advance target", duration_ms=500),
    ]
    wav_long = _make_wav(10.0)
    wav_short = _make_wav(0.5)
    held: dict[int, list[Route]] = {1: [], 4: [], 7: []}
    released: set[int] = set()

    def handle(route: Route) -> None:
        url = route.request.url
        for tid in (1, 4, 7):
            if f"/turns/{tid}/audio" in url:
                if tid in released:
                    _serve_ranged(route, wav_long)
                else:
                    held[tid].append(route)
                return
        for tid in (2, 5, 8):
            if f"/turns/{tid}/audio" in url:
                _serve_ranged(route, wav_short)
                return
        route.fulfill(status=404, content_type="text/plain", body="missing")

    def release(tid: int) -> None:
        released.add(tid)
        while held[tid]:
            route = held[tid].pop(0)
            try:
                _serve_ranged(route, wav_long)
            except Exception:
                pass

    app.page.route(f"**/api/sessions/{SESSION}/turns/*/audio", handle)
    _install_recorders(app)
    _open_session(app, turns, 390)

    page = app.page
    msg1, msg4, msg7 = _msg(app, 1), _msg(app, 4), _msg(app, 7)
    bars1, bars4, bars7 = (
        msg1.locator(".wave-bars"),
        msg4.locator(".wave-bars"),
        msg7.locator(".wave-bars"),
    )

    try:
        # 1. Start clip 1 while stalled, pause, tap 65%, then press Play BEFORE bytes arrive.
        msg1.locator(".play-button").click()
        for _ in range(60):
            if held[1]:
                break
            page.wait_for_timeout(50)
        assert held[1], "expected clip 1 initial request to be held"
        assert (
            page.evaluate(
                "() => { const a = document.querySelector('audio[hidden]'); return Boolean(a && a.readyState <= HTMLMediaElement.HAVE_METADATA); }"
            )
            is True
        )

        msg1.locator(".play-button").click()
        page.wait_for_function("() => document.querySelector('audio[hidden]').paused", timeout=8_000)
        expect(msg1.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")

        _tap_wave(bars1, 0.65)
        aria_before = int(bars1.get_attribute("aria-valuenow") or "0")
        assert 56 <= aria_before <= 74, f"pending 65% target not painted before Play: {aria_before}"

        # Press Play while bytes are still stalled (HAVE_NOTHING / <= HAVE_METADATA).
        msg1.locator(".play-button").click()
        expect(msg1.locator(".play-button")).to_have_attribute("aria-label", "Pause message audio")
        aria_after_play = int(bars1.get_attribute("aria-valuenow") or "0")
        assert 56 <= aria_after_play <= 74, (
            f"pressing Play while buffering dropped pending 65% visual progress: {aria_after_play}"
        )

        release(1)
        page.wait_for_function(
            """() => {
                const a = document.querySelector('audio[hidden]');
                return a && a.src.includes('/turns/1/audio')
                    && !a.paused && !a.seeking
                    && a.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA;
            }""",
            timeout=8_000,
        )
        page.wait_for_timeout(200)
        state1 = cast(
            dict[str, object],
            page.evaluate(
                """() => {
                    const a = document.querySelector('audio[hidden]');
                    return {
                        paused: a.paused,
                        ended: a.ended,
                        currentTime: a.currentTime,
                        readyState: a.readyState,
                    };
                }"""
            ),
        )
        assert state1["paused"] is False, f"clip 1 failed to play after bytes arrived: {state1}"
        assert 5.5 <= cast(float, state1["currentTime"]) <= 8.2, (
            f"pressing Play before bytes arrived dropped 65% pending seek (got {state1})"
        )
        msg1.locator(".play-button").click()
        page.wait_for_function("() => document.querySelector('audio[hidden]').paused", timeout=8_000)

        # 2. Same sequence with autoAdvanceEnabled: false opt-out tapped at 92% -> stays opted out.
        page.evaluate("() => { window.__playbackLog = []; }")
        page.evaluate(
            """() => {
                void window.Companion.playMessage(
                    document.querySelector('#chat .msg[data-turn-id="4"]'),
                    { autoAdvanceEnabled: false }
                );
            }"""
        )
        for _ in range(60):
            if held[4]:
                break
            page.wait_for_timeout(50)
        assert held[4], "expected clip 4 initial request to be held"
        msg4.locator(".play-button").click()
        page.wait_for_function("() => document.querySelector('audio[hidden]').paused", timeout=8_000)
        _tap_wave(bars4, 0.92)
        msg4.locator(".play-button").click()
        release(4)
        page.wait_for_function(
            """() => {
                const a = document.querySelector('audio[hidden]');
                return a && a.src.includes('/turns/4/audio') && !a.paused && !a.seeking
                    && a.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA;
            }""",
            timeout=8_000,
        )
        started_at_4 = cast(float, page.evaluate("() => document.querySelector('audio[hidden]').currentTime"))
        assert started_at_4 >= 8.0, f"clip 4 dropped pending 92% seek: {started_at_4}s"
        page.wait_for_function(
            """() => {
                const a = document.querySelector('audio[hidden]');
                return a && ((a.ended && a.src.includes('/turns/4/audio')) || a.src.includes('/turns/5/audio'));
            }""",
            timeout=8_000,
        )
        page.wait_for_timeout(300)
        assert _played_runs(app) == [4], f"clip 4 lost autoAdvanceEnabled=false opt-out: {_played_runs(app)}"

        # 3. Normal clip tapped at 92% while paused+buffering, then Play before bytes arrive ->
        # starts near 9.2s and DOES restore autoAdvanceEnabled to advance into clip 8.
        page.evaluate("() => { window.__playbackLog = []; }")
        msg7.locator(".play-button").click()
        for _ in range(60):
            if held[7]:
                break
            page.wait_for_timeout(50)
        assert held[7], "expected clip 7 initial request to be held"
        msg7.locator(".play-button").click()
        page.wait_for_function("() => document.querySelector('audio[hidden]').paused", timeout=8_000)
        _tap_wave(bars7, 0.92)
        msg7.locator(".play-button").click()
        release(7)
        page.wait_for_function(
            """() => {
                const a = document.querySelector('audio[hidden]');
                return a && a.ended && a.src.includes('/turns/8/audio');
            }""",
            timeout=8_000,
        )
        assert _played_runs(app) == [7, 8], (
            f"resumed normal clip after paused buffering seek failed to auto-advance: {_played_runs(app)}"
        )
        _expect_reset_idle(msg7)
        _expect_reset_idle(_msg(app, 8))
        _assert_containment(page, 390, "after-buffering-play-resume")
    finally:
        for tid in (1, 4, 7):
            released.add(tid)
            for route in held[tid]:
                try:
                    route.abort()
                except Exception:
                    pass


def test_rebuild_between_media_end_and_ended_listener_resets_the_visible_waveform(app: AppHarness) -> None:
    _route_audio(app, {1: 2.4, 2: 0.5})
    _install_recorders(app)
    _open_session(app, [
        _turn(1, "user", "Rebuild at end", duration_ms=2400),
        _turn(2, "assistant", "Next", duration_ms=500),
    ], 390)
    page = app.page
    first = _msg(app, 1)
    page.evaluate("""() => {
        document.addEventListener('ended', () => {
            const msg = document.querySelector('#chat .msg[data-turn-id="1"]');
            const wave = msg.querySelector('.voice-wave');
            wave.remove();
            Companion.addPlayButton(msg, msg.dataset.audioUrl, {durationMs: 2400});
            msg.dataset.rebuilt = 'true';
        }, {capture: true, once: true});
    }""")
    first.locator(".play-button").click()
    bars = first.locator(".wave-bars")
    box = _wave_box(bars)
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    expect(bars).to_have_attribute("data-scrubbing", "true")
    expect(first).to_have_attribute("data-rebuilt", "true")
    page.mouse.up()
    page.wait_for_function("""() => {
        const a = document.querySelector('audio[hidden]');
        return a.ended && a.src.includes('/turns/2/audio');
    }""", timeout=8_000)
    assert _played_runs(app) == [1, 2]
    _expect_reset_idle(first)
    _expect_reset_idle(_msg(app, 2))


def test_rebuilding_waveform_after_deferred_end_clears_stale_scrub_state(
    app: AppHarness,
) -> None:
    """When clip 1 hits natural ended while scrubbed (deferred) and its waveform DOM is rebuilt
    and rebound via addPlayButton, the stale deferred end and scrub state must be cleared cleanly
    so a subsequent tap on the rebuilt ended waveform stays paused instead of starting playback.
    """
    # A 600 ms clip can finish and advance while WebKit is still delivering pointerdown.
    turns = [
        _turn(1, "user", "Rebuild me (no next)", duration_ms=2400),
        _turn(2, "assistant", "Text barrier", has_audio=False),
        _turn(3, "user", "Rebuild me (source changed)", duration_ms=2400),
        _turn(4, "assistant", "Next clip", duration_ms=500),
        _turn(5, "assistant", "Barrier 2", has_audio=False),
        _turn(6, "user", "Rebuild me (in-place next)", duration_ms=2400),
        _turn(7, "assistant", "Auto-advance after rebuild", duration_ms=500),
    ]
    _route_audio(app, {1: 2.4, 3: 2.4, 4: 0.5, 6: 2.4, 7: 0.5})
    _install_recorders(app)
    _open_session(app, turns, 390)

    page = app.page
    msg1, msg3, msg4 = _msg(app, 1), _msg(app, 3), _msg(app, 4)

    # 1. Play clip 1, hold drag across natural end (deferred), rebuild the same .voice-wave in place.
    bars1 = msg1.locator(".wave-bars")
    msg1.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    box1 = _wave_box(bars1)
    y1 = box1["y"] + box1["height"] / 2
    page.mouse.move(box1["x"] + box1["width"] * 0.20, y1)
    page.mouse.down()
    expect(bars1).to_have_attribute("data-scrubbing", "true")
    assert _played_runs(app) == [1]
    page.mouse.move(box1["x"] + box1["width"] * 0.50, y1, steps=3)

    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/1/audio'); }",
        timeout=8_000,
    )
    page.wait_for_timeout(150)

    # Remove old .voice-wave and immediately call addPlayButton with the same URL (before pointerup).
    page.evaluate(
        """() => {
            const msg = document.querySelector('#chat .msg[data-turn-id="1"]');
            const url = msg.dataset.audioUrl;
            const peaks = msg.dataset.peaks || null;
            const durationMs = Number(msg.dataset.audioDurationMs);
            msg.querySelector(':scope > .voice-wave')?.remove();
            window.Companion.addPlayButton(msg, url, { peaks, durationMs, transcript: 'Rebuild me (no next)' });
        }"""
    )
    page.mouse.up()
    page.wait_for_timeout(150)

    rebuilt_bars1 = msg1.locator(".wave-bars")
    expect(rebuilt_bars1).not_to_have_attribute("data-scrubbing", "true")
    expect(msg1.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")
    assert page.evaluate("() => window.VoiceWave.isScrubbing()") is False
    assert page.evaluate("() => window.__completedReceipts") == [1]

    # Subsequent tap at 40% on the rebuilt ended waveform MUST seek and stay paused (not auto-play).
    play_calls_before = cast(int, page.evaluate("() => window.__playbackLog.length"))
    _tap_wave(rebuilt_bars1, 0.40)
    page.wait_for_function(
        """() => {
            const a = document.querySelector('audio[hidden]');
            return a && a.src.includes('/turns/1/audio') && !a.seeking
                && Math.abs(a.currentTime - 0.40 * a.duration) <= 0.12;
        }""",
        timeout=8_000,
    )
    page.wait_for_timeout(300)
    after_tap = cast(
        dict[str, object],
        page.evaluate(
            """() => {
                const a = document.querySelector('audio[hidden]');
                return { paused: a.paused, currentTime: a.currentTime, playCalls: window.__playbackLog.length };
            }"""
        ),
    )
    assert after_tap["paused"] is True, f"tap on rebuilt waveform unexpectedly played: {after_tap}"
    assert after_tap["playCalls"] == play_calls_before, (
        f"tap on rebuilt waveform called audio.play(): {after_tap} (before={play_calls_before})"
    )
    expect(msg1.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")

    # 2. Same waveform replaced with a DIFFERENT URL via addPlayButton after deferred end:
    # must NOT falsely auto-advance to clip 4.
    page.evaluate("() => { window.__playbackLog = []; }")
    bars3 = msg3.locator(".wave-bars")
    msg3.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.src.includes('/turns/3/audio') && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    box3 = _wave_box(bars3)
    y3 = box3["y"] + box3["height"] / 2
    page.mouse.move(box3["x"] + box3["width"] * 0.20, y3)
    page.mouse.down()
    expect(bars3).to_have_attribute("data-scrubbing", "true")
    assert _played_runs(app) == [3]
    page.mouse.move(box3["x"] + box3["width"] * 0.45, y3, steps=3)
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/3/audio'); }",
        timeout=8_000,
    )
    page.evaluate(
        """() => {
            const msg = document.querySelector('#chat .msg[data-turn-id="3"]');
            const newUrl = msg.dataset.audioUrl.replace('/turns/3/audio', '/turns/4/audio');
            window.Companion.addPlayButton(msg, newUrl, { peaks: msg.dataset.peaks || null, durationMs: 500 });
        }"""
    )
    page.mouse.up()
    page.wait_for_timeout(300)
    assert _played_runs(app) == [3], f"source change during deferred end auto-advanced: {_played_runs(app)}"
    expect(msg4.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")

    # 3. Same waveform rebuilt in place while followed by clip 7: resolves deferred end and
    # advances once to clip 7, without leaving clip 6's Play icon or scrub state stuck.
    page.evaluate("() => { window.__playbackLog = []; }")
    msg6, msg7 = _msg(app, 6), _msg(app, 7)
    bars6 = msg6.locator(".wave-bars")
    msg6.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.src.includes('/turns/6/audio') && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    box6 = _wave_box(bars6)
    y6 = box6["y"] + box6["height"] / 2
    page.mouse.move(box6["x"] + box6["width"] * 0.20, y6)
    page.mouse.down()
    expect(bars6).to_have_attribute("data-scrubbing", "true")
    assert _played_runs(app) == [6]
    page.mouse.move(box6["x"] + box6["width"] * 0.45, y6, steps=3)
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/6/audio'); }",
        timeout=8_000,
    )
    page.evaluate(
        """() => {
            const msg = document.querySelector('#chat .msg[data-turn-id="6"]');
            const url = msg.dataset.audioUrl;
            const peaks = msg.dataset.peaks || null;
            const durationMs = Number(msg.dataset.audioDurationMs);
            msg.querySelector(':scope > .voice-wave')?.remove();
            window.Companion.addPlayButton(msg, url, { peaks, durationMs, transcript: 'Rebuild me (in-place next)' });
        }"""
    )
    page.mouse.up()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/7/audio'); }",
        timeout=8_000,
    )
    assert _played_runs(app) == [6, 7], f"rebuild after deferred end failed to advance once: {_played_runs(app)}"
    _expect_reset_idle(msg6)
    _expect_reset_idle(msg7)
    _assert_containment(page, 390, "after-waveform-rebuild-deferred-end")


def test_keyboard_seek_while_pointer_scrub_held_does_not_start_next_clip(
    app: AppHarness,
) -> None:
    """Pressing End (or ArrowRight/Home) on a focused waveform while holding a pointer scrub
    across clip 1's natural end must NOT commit a seek or start clip 2 while the pointer is held;
    releasing the pointer afterward resolves the deferred scrub cleanly.
    """
    turns = [
        _turn(1, "user", "Clip 1 held end", duration_ms=600),
        _turn(2, "assistant", "Clip 2 must wait", duration_ms=500),
        _turn(3, "assistant", "Barrier", has_audio=False),
        _turn(4, "user", "Clip 4 drag override", duration_ms=600),
        _turn(5, "assistant", "Clip 5 after resume", duration_ms=500),
    ]
    _route_audio(app, {1: 0.6, 2: 0.5, 4: 0.6, 5: 0.5})
    _install_recorders(app)
    _open_session(app, turns, 390)

    page = app.page
    msg1, msg2, msg4 = _msg(app, 1), _msg(app, 2), _msg(app, 4)

    # 1. Focus waveform 1, play clip 1, hold pointer drag across natural end, press End while held.
    bars1 = msg1.locator(".wave-bars")
    msg1.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    bars1.focus()
    box1 = _wave_box(bars1)
    y1 = box1["y"] + box1["height"] / 2
    page.mouse.move(box1["x"] + box1["width"] * 0.25, y1)
    page.mouse.down()
    expect(bars1).to_have_attribute("data-scrubbing", "true")
    page.mouse.move(box1["x"] + box1["width"] * 0.40, y1, steps=3)

    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/1/audio'); }",
        timeout=8_000,
    )
    page.wait_for_timeout(150)

    # Press End while the pointer is still held: clip 2 MUST NOT start yet.
    default_prevented = cast(
        bool,
        page.evaluate(
            """() => {
                const bars = document.querySelector('#chat .msg[data-turn-id="1"] .wave-bars');
                bars.focus();
                const ev = new KeyboardEvent('keydown', { key: 'End', bubbles: true, cancelable: true });
                bars.dispatchEvent(ev);
                return ev.defaultPrevented;
            }"""
        ),
    )
    assert default_prevented is True
    page.wait_for_timeout(300)
    assert _played_runs(app) == [1], (
        f"pressing End while pointer scrub was held started clip 2 early: {_played_runs(app)}"
    )
    expect(bars1).to_have_attribute("data-scrubbing", "true")
    expect(msg2.locator(".play-button")).to_have_attribute("aria-label", "Play message audio")

    # Release pointer without moving further -> resolves cleanly and plays clip 2 once.
    page.mouse.up()
    expect(bars1).not_to_have_attribute("data-scrubbing", "true")
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/2/audio'); }",
        timeout=8_000,
    )
    assert _played_runs(app) == [1, 2], f"release after End-while-held failed: {_played_runs(app)}"
    _expect_reset_idle(msg1)
    _expect_reset_idle(msg2)

    # 2. Also verify pointer drag at 40% + ArrowRight/End while held still never starts clip 5
    # while held, and dragging to 35% + releasing resumes clip 4 (not stuck).
    page.evaluate("() => { window.__playbackLog = []; }")
    bars4 = msg4.locator(".wave-bars")
    msg4.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.src.includes('/turns/4/audio') && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    bars4.focus()
    box4 = _wave_box(bars4)
    y4 = box4["y"] + box4["height"] / 2
    page.mouse.move(box4["x"] + box4["width"] * 0.25, y4)
    page.mouse.down()
    expect(bars4).to_have_attribute("data-scrubbing", "true")
    page.mouse.move(box4["x"] + box4["width"] * 0.40, y4, steps=3)
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/4/audio'); }",
        timeout=8_000,
    )
    page.keyboard.press("End")
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(250)
    assert _played_runs(app) == [4], (
        f"End/ArrowRight while pointer scrub held started clip 5: {_played_runs(app)}"
    )
    page.mouse.move(box4["x"] + box4["width"] * 0.35, y4, steps=2)
    log_before_up = cast(int, page.evaluate("() => window.__playbackLog.length"))
    page.mouse.up()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/5/audio'); }",
        timeout=8_000,
    )
    after_up = cast(
        list[dict[str, object]],
        page.evaluate("(n) => window.__playbackLog.slice(n)", log_before_up),
    )
    assert "/turns/4/audio" in str(after_up[0]["src"]), (
        f"moving pointer to 35% after End-while-held did not resume clip 4: {after_up}"
    )
    assert _played_runs(app) == [4, 5]


def test_rebuilding_full_transcript_during_deferred_end_still_auto_advances(
    app: AppHarness,
) -> None:
    """Rebuilding the full transcript container via `replaceChildren` while a pointer
    scrub holds clip 1 at its natural end must defer `finalizeEndedPlayback()` until
    the message observer mounts clip 2's Play button, so auto-advance still fires once."""
    turns = [
        _turn(1, "user", "Clip 1 full rebuild", duration_ms=600),
        _turn(2, "assistant", "Clip 2 mounted later in same batch", duration_ms=500),
    ]
    _route_audio(app, {1: 0.6, 2: 0.5})
    _install_recorders(app)
    _open_session(app, turns, 390)

    page = app.page
    msg1 = _msg(app, 1)
    bars1 = msg1.locator(".wave-bars")
    msg1.locator(".play-button").click()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && !a.paused && a.src.includes('/turns/1/audio') && a.currentTime > 0.05; }",
        timeout=8_000,
    )
    box1 = _wave_box(bars1)
    y1 = box1["y"] + box1["height"] / 2
    page.mouse.move(box1["x"] + box1["width"] * 0.20, y1)
    page.mouse.down()
    expect(bars1).to_have_attribute("data-scrubbing", "true")
    page.mouse.move(box1["x"] + box1["width"] * 0.45, y1, steps=3)
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/1/audio'); }",
        timeout=8_000,
    )

    # Replace the entire #chat transcript in one MutationObserver batch with fresh
    # un-decorated message nodes (neither has a .voice-wave/.play-button yet).
    page.evaluate(
        """() => {
            const chat = document.getElementById('chat');
            const fresh = (tid) => {
                const orig = chat.querySelector(`.msg[data-turn-id="${tid}"]`);
                const node = orig.cloneNode(true);
                node.querySelector('.voice-wave, .message-playback')?.remove();
                delete node.dataset.companionDecorated;
                if (tid === 1) delete node.dataset.audioDurationMs;
                node.querySelector(':scope > .assistant-chip')?.remove();
                return node;
            };
            chat.replaceChildren(fresh(1), fresh(2));
        }"""
    )
    page.mouse.up()
    page.wait_for_function(
        "() => { const a = document.querySelector('audio[hidden]'); return a && a.ended && a.src.includes('/turns/2/audio'); }",
        timeout=8_000,
    )
    assert _played_runs(app) == [1, 2], (
        f"full transcript rebuild dropped auto-advance after deferred end: {_played_runs(app)}"
    )
    _expect_reset_idle(_msg(app, 1))
    _expect_reset_idle(_msg(app, 2))
    assert _msg(app, 1).locator(".voice-duration").inner_text().strip() == "0:01"
    _assert_containment(page, 390, "after-full-transcript-rebuild-deferred-end")


def test_rebuilding_waveform_while_buffering_preserves_pending_seek_preview(
    app: AppHarness,
) -> None:
    """Rebuilding a paused buffering clip's waveform after tapping a 65% pending seek
    must transfer the 65% visual preview to the replacement button both immediately
    after rebuild and after pressing Play while bytes remain stalled."""
    turns = [_turn(1, "user", "Stalled clip rebuilt", duration_ms=10_000)]
    wav_long = _make_wav(10.0)
    held: list[Route] = []
    released = False

    def handle(route: Route) -> None:
        if "/turns/1/audio" in route.request.url:
            if released:
                _serve_ranged(route, wav_long)
            else:
                held.append(route)
            return
        route.fulfill(status=404, content_type="text/plain", body="missing")

    def release() -> None:
        nonlocal released
        released = True
        while held:
            route = held.pop(0)
            try:
                _serve_ranged(route, wav_long)
            except Exception:
                pass

    app.page.route(f"**/api/sessions/{SESSION}/turns/*/audio", handle)
    _install_recorders(app)
    _open_session(app, turns, 390)

    page = app.page
    msg1 = _msg(app, 1)
    try:
        msg1.locator(".play-button").click()
        for _ in range(60):
            if held:
                break
            page.wait_for_timeout(50)
        assert held, "expected clip 1 initial request to be held"

        # Pause while buffering and tap 65%.
        msg1.locator(".play-button").click()
        page.wait_for_function("() => document.querySelector('audio[hidden]').paused", timeout=8_000)
        bars1 = msg1.locator(".wave-bars")
        _tap_wave(bars1, 0.65)
        aria_before = int(bars1.get_attribute("aria-valuenow") or "0")
        assert 56 <= aria_before <= 74, f"expected ~65% before rebuild, got {aria_before}"

        # Rebuild the message waveform in #chat while bytes remain stalled.
        page.evaluate(
            """() => {
                const chat = document.getElementById('chat');
                const orig = chat.querySelector('.msg[data-turn-id="1"]');
                const node = orig.cloneNode(true);
                node.querySelector('.voice-wave, .message-playback')?.remove();
                delete node.dataset.companionDecorated;
                node.querySelector(':scope > .assistant-chip')?.remove();
                chat.replaceChildren(node);
            }"""
        )
        new_msg1 = _msg(app, 1)
        new_bars1 = new_msg1.locator(".wave-bars")
        expect(new_bars1).to_be_visible()
        aria_rebuilt = int(new_bars1.get_attribute("aria-valuenow") or "0")
        played_rebuilt = new_msg1.locator(".wave-bar.played").count()
        assert 56 <= aria_rebuilt <= 74, (
            f"rebuild while buffering reset pending 65% preview to {aria_rebuilt}%"
        )
        assert played_rebuilt >= 20, f"expected ~26 played bars after rebuild, got {played_rebuilt}"

        # Press Play while still buffering: preview stays at ~65% (not 0%).
        new_msg1.locator(".play-button").click()
        expect(new_msg1.locator(".play-button")).to_have_attribute("aria-label", "Pause message audio")
        page.wait_for_timeout(120)
        aria_playing = int(new_bars1.get_attribute("aria-valuenow") or "0")
        assert 56 <= aria_playing <= 74, (
            f"pressing Play after rebuild reset pending preview to {aria_playing}%"
        )

        # Release bytes: playback begins near 6.5s.
        release()
        page.wait_for_function(
            """() => {
                const a = document.querySelector('audio[hidden]');
                return a && !a.paused && !a.seeking && a.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA;
            }""",
            timeout=8_000,
        )
        page.wait_for_timeout(200)
        current_time = float(page.evaluate("() => document.querySelector('audio[hidden]').currentTime"))
        assert 5.5 <= current_time <= 8.2, f"expected playback near 6.5s, got {current_time}"
    finally:
        release()
