"""The app must fit the phone it is opened on — every phone, not just the one
the harness defaults to.

The owner opened the PWA on their Android and the screen overflowed sideways: a
proactive "You there?" standing as the conversation's serif heading, the same
words again as a bubble, and something below wider than the display could hold.
The suite only ever rendered one width, so a layout that fit at 390 and broke at
360 had nowhere to be caught.

This is the multi-viewport guard that widens that. It arrives cold at the real
proactive conversation — a titled check-in, its greeting, a spoken reply with a
waveform card, and the unbreakable link that is the classic thing a bubble
cannot wrap — and measures the shipped layout across the span of phone widths
the owner's device lives in. It pins one honest thing: **no element's box reaches
past the right edge of the screen it is drawn on**, at any of those widths.

What it does *not* reach, and does not pretend to: box geometry is not paint. A
word clipped inside an `overflow:hidden` bubble, or a heading widened past the
edge by the real serif display font the headless browser never loads, has a box
that still fits — and this measures boxes. That residue is real (the owner saw
it) and lives in `docs/DEVICE-SMOKE.md` under the multi-viewport pass, because it
is a real-device render the harness cannot reproduce. This guard holds the line
it *can* hold, and the companion test below proves it would break if that line
moved — a guard that cannot fail is worth nothing.
"""

from __future__ import annotations

from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

# The phone widths the owner's device and its siblings actually report, small to
# large. 320 is the narrowest phone still shipping; 360/390 are the commonest
# Android points; 414 is the large-phone class. A layout that only fits one is a
# layout that overflows the rest.
PHONE_WIDTHS = (320, 360, 390, 414)

SESSION = "sess-outreach"
# The proactive greeting, and the conversation's auto-title. The owner sees it
# twice — once as the heading `setSessionTitle` draws, once as the turn itself —
# because that is the pair the screenshot shows above the overflow, and a card
# wide enough to overflow has to be measured beneath them.
GREETING = "You there?"

# A spoken assistant reply: `has_audio` with peaks is what makes `addMessage`
# hand the turn to companion.js, which builds the waveform card whose fixed bar
# run is the first suspect for a row too wide to fit a narrow phone. The
# transcript is long enough that a bubble which refused to wrap would overflow on
# its own — so the guard covers both the card and the prose, not just one.
PEAKS = [0.12, 0.44, 0.81, 0.33, 0.9, 0.27, 0.6, 0.15, 0.72, 0.5, 0.38, 0.66]
LONG_REPLY = (
    "I'm really glad you opened this — I was thinking about the week you had and "
    "wanted to hear how the morning actually went before anything else."
)

# The server's own shape, field for field (see `session_detail` / `_client_turns`
# in `server/app.py`), so the layout under test is fed the turns the real
# endpoint would send, not a convenient shorthand a mismatch could hide behind.
DETAIL: dict[str, object] = {
    "session": {
        "id": SESSION,
        "started_at": "2026-07-23T02:10:00+00:00",
        "ended_at": None,
        "summary": None,
        "title": GREETING,
        "recap": None,
        "title_source": "auto",
    },
    "turns": [
        {
            "id": 1,
            "session_id": SESSION,
            "ts": "2026-07-23T02:10:00+00:00",
            "role": "assistant",
            "modality": "text",
            "language": "en",
            "text": GREETING,
            "has_audio": False,
            "peaks": None,
        },
        {
            "id": 2,
            "session_id": SESSION,
            "ts": "2026-07-23T02:11:30+00:00",
            "role": "user",
            "modality": "voice",
            "language": "en",
            "text": "yeah, just got in — long day",
            "has_audio": False,
            "peaks": None,
        },
        # An unbreakable token — a link the owner pasted, an address, a long
        # handle — is the classic thing a message bubble cannot wrap and so
        # scrolls the whole screen sideways on a narrow phone. If the bubble has
        # no `overflow-wrap`, this turn is what reaches past the right edge.
        {
            "id": 4,
            "session_id": SESSION,
            "ts": "2026-07-23T02:12:05+00:00",
            "role": "user",
            "modality": "text",
            "language": "en",
            "text": "here https://example.com/a-really-long-unbreakable-path-"
            "abcdefghijklmnopqrstuvwxyz0123456789-that-cannot-wrap-anywhere",
            "has_audio": False,
            "peaks": None,
        },
        {
            "id": 3,
            "session_id": SESSION,
            "ts": "2026-07-23T02:11:40+00:00",
            "role": "assistant",
            "modality": "voice",
            "language": "en",
            "text": LONG_REPLY,
            "has_audio": True,
            "peaks": PEAKS,
        },
    ],
}
TURNS = cast("list[dict[str, object]]", DETAIL["turns"])

_ACTIVE_SUMMARY: dict[str, object] = {
    "id": SESSION,
    "started_at": "2026-07-23T02:10:00+00:00",
    "ended_at": None,
    "summary": None,
    "title": GREETING,
    "recap": None,
    "title_source": "auto",
    "persona": "luna",
    "turn_count": len(TURNS),
    "preview": LONG_REPLY,
    "pinned": False,
}


def _arrive_at_the_outreach(app: AppHarness) -> None:
    """Come back cold to the proactive conversation the screenshot was taken in:
    unfinalized, with words in it, so arrival reads it onto the screen (no peer,
    no microphone) exactly as the owner met it."""
    app.api["/api/resumable"] = {"session_id": None}
    app.api["/api/sessions"] = {"sessions": [_ACTIVE_SUMMARY]}
    app.api[f"/api/sessions/{SESSION}"] = DETAIL
    app.reopen()


def _wait_for_the_transcript(app: AppHarness) -> None:
    app.page.wait_for_function(
        "(text) => document.getElementById('chat').textContent.includes(text)",
        arg="long day",
        timeout=8000,
    )


def _wait_for_the_voice_card(app: AppHarness) -> None:
    """The waveform card is attached by companion.js's observer a frame after the
    turn lands, so the card that might overflow has to be on screen before the
    measurement — otherwise a green here would only mean it had not drawn yet."""
    app.page.wait_for_function(
        "() => document.querySelector('#chat .voice-wave') !== null",
        timeout=8000,
    )


def _elements_past_the_right_edge(app: AppHarness) -> list[dict[str, object]]:
    """Every visible element the page draws whose box reaches past the right edge
    of the viewport, named. The horizontal overflow the owner sees is exactly
    this: something with a right edge beyond the screen's width. Hidden panels and
    the collapsed portrait are `display:none` or height-zero and drop out; a
    one-pixel slack absorbs sub-pixel rounding so only real bleed is reported."""
    return app.page.evaluate(
        """() => {
            const limit = document.documentElement.clientWidth;
            const offenders = [];
            for (const el of document.querySelectorAll("body *")) {
                if (el.closest("[hidden]")) continue;
                const style = getComputedStyle(el);
                if (style.display === "none" || style.visibility === "hidden") continue;
                const rect = el.getBoundingClientRect();
                if (rect.width === 0 || rect.height === 0) continue;
                if (rect.right <= limit + 1) continue;
                const cls = typeof el.className === "string" ? el.className.trim() : "";
                offenders.push({
                    selector: el.tagName.toLowerCase()
                        + (el.id ? "#" + el.id : "")
                        + (cls ? "." + cls.split(/\\s+/).join(".") : ""),
                    right: Math.round(rect.right),
                    width: Math.round(rect.width),
                    limit,
                });
            }
            return offenders;
        }"""
    )


@pytest.mark.parametrize("width", PHONE_WIDTHS)
def test_arriving_never_overflows_the_phone_it_is_opened_on(
    app: AppHarness,
    width: int,
) -> None:
    """The shipped layout's boxes fit every phone width, greeting and card and
    unbreakable link and all. Green here is the guard holding; a future change
    that lets a bubble or the waveform row grow past the edge turns one of these
    widths red and names what grew. This is the multi-viewport coverage the owner
    asked for after opening the app to a sideways scroll."""
    app.page.set_viewport_size({"width": width, "height": 844})
    _arrive_at_the_outreach(app)
    _wait_for_the_transcript(app)
    _wait_for_the_voice_card(app)

    offenders = _elements_past_the_right_edge(app)
    app.screenshot(f"viewport-overflow-{width}")
    assert not offenders, f"at {width}px the layout overflowed sideways: " + "; ".join(
        f"{o['selector']} reaches {o['right']}px (width {o['width']}px) "
        f"past a {o['limit']}px screen"
        for o in offenders
    )


def test_the_overflow_detector_catches_an_element_that_does_overflow(
    app: AppHarness,
) -> None:
    """The guard above is only worth its green if it would go red for a real one.
    Plant a box wider than the screen and require the detector to name it — the
    same way it would name a bubble or a card that stopped fitting. Without this,
    a detector quietly broken to return nothing would make every width above pass
    for the wrong reason.

    The probe uses `min-width`, not `width`, on purpose. A plain over-wide `width`
    is clamped by the transcript's `max-width: 100%` discipline — the very
    discipline that keeps the owner's bubbles from overflowing — so it would prove
    nothing. `min-width` defeats that clamp, which is exactly how a real overflow
    still gets through: an intrinsic-width row that cannot shrink (a waveform of
    fixed-min-width bars, a wide table) is the shape that escapes, and the shape
    this has to catch."""
    app.page.set_viewport_size({"width": 360, "height": 844})
    _arrive_at_the_outreach(app)
    _wait_for_the_transcript(app)

    assert not _elements_past_the_right_edge(app), (
        "the layout already overflowed before the probe was planted"
    )
    app.page.evaluate(
        """() => {
            const wide = document.createElement("div");
            wide.id = "overflow-probe";
            // `flex: none` and a min-height so the transcript's flex column cannot
            // collapse the probe to zero height — a zero-height box paints nothing
            // and the detector rightly ignores it, so a realistic probe has to
            // occupy real height the way an overflowing bubble or card would.
            wide.style.cssText = "min-width: 3000px; min-height: 4px; flex: none;";
            document.getElementById("chat").appendChild(wide);
        }"""
    )

    offenders = _elements_past_the_right_edge(app)
    assert any(
        str(o["selector"]).startswith("div#overflow-probe") for o in offenders
    ), f"the detector missed a 3000px element on a 360px screen: {offenders}"


@pytest.mark.parametrize("width", [320, 360, 390, 412])
def test_voice_wave_stays_inside_decorated_assistant_bubble(
    app: AppHarness,
    width: int,
) -> None:
    """The voice waveform row and its duration label must stay strictly
    inside Luna's decorated assistant bubble on narrow Android viewports, with
    all 40 waveform bars visible and positive-width.

    Checking only the viewport's right edge misses this regression: `.msg` is
    left-aligned at `max-width: 92%`, so `.voice-duration` can bleed past the
    bubble's right border while still sitting inside the viewport."""
    app.page.set_viewport_size({"width": width, "height": 844})
    _arrive_at_the_outreach(app)
    _wait_for_the_transcript(app)
    _wait_for_the_voice_card(app)
    _assert_decorated_assistant_wave_fits(app, width)

    if width in (390, 412):
        app.page.evaluate(
            """() => {
                document.documentElement.style.fontSize = "130%";
                document.querySelector("#chat .msg.assistant .voice-duration").textContent = "0:05";
            }"""
        )
        _assert_decorated_assistant_wave_fits(app, width)


def _assert_decorated_assistant_wave_fits(app: AppHarness, width: int) -> None:
    metrics = cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => {
                const msg = document.querySelector(
                    '#chat .msg.assistant[data-companion-decorated="true"]:has(.voice-wave)'
                );
                if (!msg) return { found: false };
                const wave = msg.querySelector(".voice-wave");
                const row = msg.querySelector(".voice-wave-row");
                const barsWrap = msg.querySelector(".wave-bars");
                const duration = msg.querySelector(".voice-duration");
                const bars = [...msg.querySelectorAll(".wave-bar")];
                const msgStyle = getComputedStyle(msg);
                const msgRect = msg.getBoundingClientRect();
                const waveRect = wave.getBoundingClientRect();
                const rowRect = row.getBoundingClientRect();
                const barsWrapRect = barsWrap.getBoundingClientRect();
                const durationRect = duration.getBoundingClientRect();
                const paddingRight = parseFloat(msgStyle.paddingRight) || 0;
                const borderRight = parseFloat(msgStyle.borderRightWidth) || 0;
                const barWidths = bars.map((b) => b.getBoundingClientRect().width);
                const barHeights = bars.map((b) => b.getBoundingClientRect().height);
                return {
                    found: true,
                    msgRight: msgRect.right,
                    paddingRight,
                    borderRight,
                    contentRight: msgRect.right - paddingRight - borderRight,
                    waveRight: waveRect.right,
                    rowRight: rowRect.right,
                    barsWrapRight: barsWrapRect.right,
                    lastBarRight: bars.length
                        ? bars[bars.length - 1].getBoundingClientRect().right
                        : 0,
                    durationLeft: durationRect.left,
                    durationRight: durationRect.right,
                    durationWidth: durationRect.width,
                    durationHeight: durationRect.height,
                    barCount: bars.length,
                    minBarWidth: barWidths.length ? Math.min(...barWidths) : 0,
                    minBarHeight: barHeights.length ? Math.min(...barHeights) : 0,
                };
            }"""
        ),
    )

    assert metrics["found"] is True, "expected a decorated assistant voice bubble"
    content_right = cast("float", metrics["contentRight"])
    msg_right = cast("float", metrics["msgRight"])
    padding_right = cast("float", metrics["paddingRight"])
    row_right = cast("float", metrics["rowRight"])
    bars_wrap_right = cast("float", metrics["barsWrapRight"])
    last_bar_right = cast("float", metrics["lastBarRight"])
    duration_left = cast("float", metrics["durationLeft"])
    duration_right = cast("float", metrics["durationRight"])

    assert row_right <= content_right + 0.5, (
        f"at {width}px .voice-wave-row right ({row_right:.2f}) overflows "
        f".msg.assistant content right ({content_right:.2f}; "
        f"msg.right={msg_right:.2f}, paddingRight={padding_right:.2f})"
    )
    assert duration_right <= msg_right - padding_right + 0.5, (
        f"at {width}px .voice-duration right ({duration_right:.2f}) overflows "
        f".msg.assistant right minus paddingRight ({msg_right - padding_right:.2f})"
    )
    assert last_bar_right <= bars_wrap_right + 0.5, (
        f"at {width}px last .wave-bar right ({last_bar_right:.2f}) overflows "
        f".wave-bars right ({bars_wrap_right:.2f})"
    )
    assert bars_wrap_right <= duration_left + 0.5, (
        f"at {width}px .wave-bars right ({bars_wrap_right:.2f}) overlaps "
        f".voice-duration left ({duration_left:.2f})"
    )
    assert cast("float", metrics["durationWidth"]) > 0
    assert cast("float", metrics["durationHeight"]) > 0
    assert metrics["barCount"] == 40
    assert cast("float", metrics["minBarWidth"]) > 0, (
        f"at {width}px at least one .wave-bar collapsed to zero width: {metrics}"
    )
    assert cast("float", metrics["minBarHeight"]) > 0, (
        f"at {width}px at least one .wave-bar collapsed to zero height: {metrics}"
    )


# The archive's 40-byte peak strings for one_sentence_16k.wav and dia-largo.wav.
VOICE_LAYOUT_PEAKS = {
    "user": "ANh2orOakIaKi3VOOgEAlc2cj7pZhm97epRhTjBkAAAAAAAAAAAAAA==",
    "assistant": "AAAAAACWbWplZnVscHZ0bnhzO3tqgHh0enR2fnRYcmYAAAAAAAAAAA==",
}
VOICE_LAYOUT_BUBBLES = {
    "user": "#chat .msg.user:has(.voice-wave)",
    "assistant": '#chat .msg.assistant[data-companion-decorated="true"]:has(.voice-wave)',
}


def _open_voice_layout(app: AppHarness, width: int) -> None:
    turns = [
        {**turn, "has_audio": True, "peaks": VOICE_LAYOUT_PEAKS[str(turn["role"])]}
        for turn in TURNS
        if turn["modality"] == "voice"
    ]
    app.page.set_viewport_size({"width": width, "height": 844})
    app.api["/api/resumable"] = {"session_id": None}
    app.api["/api/sessions"] = {
        "sessions": [{**_ACTIVE_SUMMARY, "turn_count": len(turns)}]
    }
    app.api[f"/api/sessions/{SESSION}"] = {**DETAIL, "turns": turns}
    app.reopen()
    for selector in VOICE_LAYOUT_BUBBLES.values():
        app.page.locator(f"{selector} .voice-transcript summary").wait_for()
    app.page.locator(
        f"{VOICE_LAYOUT_BUBBLES['assistant']} .assistant-chip img"
    ).wait_for()


def _voice_layout_violations(app: AppHarness, selector: str) -> list[str]:
    return app.page.locator(selector).evaluate(
        """bubble => {
            const issues = [];
            const playButton = bubble.querySelector(".play-button");
            playButton.scrollIntoView({block: "center", inline: "nearest"});
            const rect = bubble.getBoundingClientRect();
            const css = getComputedStyle(bubble);
            const content = {
                left: rect.left + parseFloat(css.borderLeftWidth) + parseFloat(css.paddingLeft),
                right: rect.right - parseFloat(css.borderRightWidth) - parseFloat(css.paddingRight),
            };
            const slack = 0.5;
            function checkBounds(name, box, parent) {
                if (box.left < parent.left - slack) {
                    issues.push(`${name} left ${box.left.toFixed(2)} < ${parent.left.toFixed(2)}`);
                }
                if (box.right > parent.right + slack) {
                    issues.push(`${name} right ${box.right.toFixed(2)} > ${parent.right.toFixed(2)}`);
                }
                if (box.width <= 0 || box.height <= 0) issues.push(`${name} has no area`);
            }
            const boxes = {};
            for (const name of ["play-button", "wave-bars", "voice-duration"]) {
                const box = bubble.querySelector(`.${name}`).getBoundingClientRect();
                boxes[name] = box;
                checkBounds(name, box, content);
            }
            const play = boxes["play-button"];
            if (play.width < 44 || play.height < 44) {
                issues.push(`play target ${play.width}×${play.height}px is smaller than 44×44px`);
            }
            const track = boxes["wave-bars"];
            const duration = boxes["voice-duration"];
            function checkPlayHit(point, x, y) {
                const hit = document.elementFromPoint(x, y);
                if (!playButton.contains(hit)) {
                    const target = hit ? [hit.localName, ...hit.classList].join(".") : "nothing";
                    issues.push(`play-button ${point} hit ${target}`);
                }
            }
            checkPlayHit("center", (play.left + play.right) / 2, (play.top + play.bottom) / 2);
            const overlap = {
                left: Math.max(play.left, duration.left),
                right: Math.min(play.right, duration.right),
                top: Math.max(play.top, duration.top),
                bottom: Math.min(play.bottom, duration.bottom),
            };
            if (overlap.right - overlap.left > slack && overlap.bottom - overlap.top > slack) {
                issues.push("play-button overlaps voice-duration");
                checkPlayHit("duration intersection", (overlap.left + overlap.right) / 2,
                    (overlap.top + overlap.bottom) / 2);
            }
            for (const [name, box] of [["play-button", play], ["voice-duration", duration]]) {
                if (Math.min(track.right, box.right) - Math.max(track.left, box.left) > slack
                    && Math.min(track.bottom, box.bottom) - Math.max(track.top, box.top) > slack) {
                    issues.push(`wave-bars overlaps ${name}`);
                }
            }
            const bars = [...bubble.querySelectorAll(".wave-bar")];
            if (bars.length !== 40) issues.push(`expected 40 bars, got ${bars.length}`);
            bars.forEach((bar, i) => checkBounds(
                `bar ${i + 1}`, bar.getBoundingClientRect(), track
            ));
            const root = document.documentElement;
            const chat = document.querySelector("#chat");
            for (const box of [root, chat]) {
                if (box.scrollWidth > box.clientWidth) {
                    issues.push(`${box.id || "page"} scrolls horizontally: `
                        + `${box.scrollWidth}px > ${box.clientWidth}px`);
                }
            }
            return issues;
        }"""
    )


@pytest.mark.parametrize("width", [320, 360, 390, 412, 414])
def test_voice_controls_fit_each_bubble(app: AppHarness, width: int) -> None:
    _open_voice_layout(app, width)
    page = app.page
    default_font = page.evaluate(
        "() => parseFloat(getComputedStyle(document.documentElement).fontSize)"
    )
    failures: list[str] = []
    for scale in (100, 130):
        font = page.evaluate(
            """scale => {
                document.documentElement.style.fontSize = `${scale}%`;
                return parseFloat(getComputedStyle(document.documentElement).fontSize);
            }""",
            scale,
        )
        assert abs(font - default_font * scale / 100) < 0.01
        for role, selector in VOICE_LAYOUT_BUBBLES.items():
            bubble = page.locator(selector)
            transcript = bubble.locator(".voice-transcript")
            for opened in (False, True):
                if (transcript.get_attribute("open") is not None) != opened:
                    transcript.locator("summary").evaluate(
                        "(summary) => summary.click()"
                    )
                assert transcript.locator("p").is_visible() is opened
                for label in ("0:05", "10:23"):
                    # Set the painted label directly so audio loading cannot affect layout timing.
                    bubble.locator(".voice-duration").evaluate(
                        "(duration, label) => { duration.textContent = label; }", label
                    )
                    context = f"{width}px {scale}% {role} open={opened} {label}"
                    failures.extend(
                        f"{context}: {issue}"
                        for issue in _voice_layout_violations(app, selector)
                    )
                    if (
                        width in (320, 414)
                        and scale == 130
                        and opened
                        and label == "10:23"
                    ):
                        app.screenshot(f"voice-layout-{width}-{role}", selector)
    assert not failures, "\n".join(failures)


def test_voice_bounds_detect_duration_outside_bubble_inside_viewport(
    app: AppHarness,
) -> None:
    _open_voice_layout(app, 360)
    selector = VOICE_LAYOUT_BUBBLES["assistant"]
    assert not _voice_layout_violations(app, selector)

    duration = app.page.locator(f"{selector} .voice-duration")
    shift = duration.evaluate(
        """label => label.closest(".msg").getBoundingClientRect().right
            - label.getBoundingClientRect().left + 2"""
    )
    app.page.add_style_tag(
        content=f"{selector} .voice-duration {{ translate: {shift}px; }}"
    )
    assert duration.evaluate(
        """label => label.getBoundingClientRect().left
                > label.closest(".msg").getBoundingClientRect().right
            && label.getBoundingClientRect().right <= document.documentElement.clientWidth"""
    )
    assert [
        issue.split(" ", 2)[:2] for issue in _voice_layout_violations(app, selector)
    ] == [["voice-duration", "right"]]


@pytest.mark.parametrize("width", [320, 360, 390])
def test_header_and_composer_fit_at_double_text_size(
    app: AppHarness, width: int
) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 844})
    app.api["/api/resumable"] = {"session_id": None}
    app.api["/api/sessions"] = {"sessions": [_ACTIVE_SUMMARY]}
    app.api[f"/api/sessions/{SESSION}"] = {
        **DETAIL,
        "turns": [{**turn, "has_audio": False} for turn in TURNS],
    }
    app.reopen()
    _wait_for_the_transcript(app)
    font_ratio = page.evaluate(
        """() => {
            const root = document.documentElement;
            const before = parseFloat(getComputedStyle(root).fontSize);
            root.style.fontSize = "200%";
            return parseFloat(getComputedStyle(root).fontSize) / before;
        }"""
    )
    assert font_ratio == 2
    assert page.locator("#chat .voice-wave").count() == 0

    failures: list[str] = []
    header = ["#history", "#avatar-pick", "#speaker", "#more"]
    for mode, controls in (
        ("voice", ["#text-toggle", "#mic", "#hands-free"]),
        ("typing", ["#text", "#send", "#mic"]),
    ):
        if mode == "typing":
            page.locator("#text-toggle").click()
            page.locator("#text").wait_for()
        issues: list[str] = page.evaluate(
            """selectors => {
                const issues = [];
                const root = document.documentElement;
                const {clientWidth, clientHeight, scrollWidth} = root;
                for (const selector of selectors) {
                    const control = document.querySelector(selector);
                    const box = control.getBoundingClientRect();
                    if (box.left < -0.5 || box.right > clientWidth + 0.5
                        || box.top < -0.5 || box.bottom > clientHeight + 0.5) {
                        issues.push(`${selector} box (${box.left.toFixed(2)}, ${box.top.toFixed(2)})
                            to (${box.right.toFixed(2)}, ${box.bottom.toFixed(2)})`
                            + ` exceeds ${clientWidth}×${clientHeight}px viewport`);
                    }
                    if (box.width < 44 || box.height < 44) {
                        issues.push(`${selector} target is smaller than 44×44px`);
                    }
                    const hit = document.elementFromPoint((box.left + box.right) / 2,
                        (box.top + box.bottom) / 2);
                    if (!control.contains(hit)) issues.push(`${selector} center is blocked`);
                }
                if (scrollWidth > clientWidth) {
                    issues.push(`page scrolls horizontally: ${scrollWidth}px > ${clientWidth}px`);
                }
                return issues;
            }""",
            [*header, *controls],
        )
        failures.extend(f"{width}px {mode}: {issue}" for issue in issues)
        if width == 320:
            app.screenshot(f"shell-320-200-{mode}")
    assert not failures, "\n".join(failures)
