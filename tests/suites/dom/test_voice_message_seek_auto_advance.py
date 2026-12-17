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
            headers={"Accept-Ranges": "bytes", "Content-Length": str(total)},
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
            headers={"Accept-Ranges": "bytes", "Content-Range": f"bytes */{total}"},
        )
        return
    chunk = body[start : end + 1]
    route.fulfill(
        status=206,
        content_type="audio/wav",
        headers={
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes {start}-{end}/{total}",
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
    box = bars.bounding_box()
    assert box is not None
    return cast(dict[str, float], box)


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
