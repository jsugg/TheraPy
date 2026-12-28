"""Tapping the hands-free button (∞) is the sole trigger for the fullscreen portrait listening view.

Owner directives (2026-12-27):
- Only the `#hands-free` (`∞`) button triggers the hands-free fullscreen portrait listening view
  (`#focus-mode`) — clicking `#avatar-frame` (centered home portrait) or `#avatar-pick` (top
  companion selector chip) never opens `#focus-mode` or turns hands-free on.
- Tapping `#hands-free` (`∞`) always opens `#focus-mode` and turns hands-free ON (both on an empty
  home screen and mid-conversation).
- Tapping `#focus-exit` (`×`) or pressing `Escape` closes `#focus-mode`, turns hands-free OFF
  (cancelling any active turn cleanly), and returns to the usual chat view containing any
  exchanged turns/bubbles — or keeps the centered home portrait visible if `#chat` is still empty
  (never collapsing into a blank black screen).
- The red recording dot (`#recording-cue`) never appears inside `#focus-mode` and never displaces
  its layout; the redundant/jargon `#focus-hint` subtitle is removed; ARIA labels use plain
  hands-free / back-to-chat wording.
- When a live assistant turn carries an actionable reflection while `#focus-mode` is open, a
  reflection card renders inside `#focus-mode` with all 4 reflection buttons.
"""

from __future__ import annotations

from typing import cast

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.dom.ramp_microphone import (
    decode_speech_band,
    open_ramp_microphone,
    play,
    ramp_span,
    speak_in_band,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _Deliveries,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_focus_mode import (
    _allow_synthetic_microphone,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser

pytestmark = pytest.mark.dom

PHONE_WIDTHS = (320, 360, 390, 414)
SPOKEN = 24_000


_LAYOUT_CHECK = """(selectors) => {
  const vw = document.documentElement.clientWidth;
  const vh = window.innerHeight;
  const issues = [];
  if (document.documentElement.scrollWidth > vw + 1) {
    issues.push(["viewport-overflow", document.documentElement.scrollWidth, vw]);
  }
  const boxes = [];
  for (const sel of selectors) {
    const el = document.querySelector(sel);
    if (!el) { issues.push(["missing", sel]); continue; }
    const style = getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" || el.hidden) {
      issues.push(["hidden", sel]);
      continue;
    }
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) {
      issues.push(["zero-box", sel, r.width, r.height]);
      continue;
    }
    if (r.left < -1 || r.right > vw + 1 || r.top < -1 || r.bottom > vh + 1) {
      issues.push(["offscreen", sel, r.left, r.top, r.right, r.bottom, vw, vh]);
    }
    if (el.id !== "focus-avatar-frame" && el.scrollWidth > el.clientWidth + 1) {
      issues.push(["scroll-overflow", sel, el.scrollWidth, el.clientWidth]);
    }
    boxes.push([sel, r]);
  }
  const focusOverlay = document.getElementById("focus-mode");
  if (focusOverlay && focusOverlay.scrollWidth > focusOverlay.clientWidth + 1) {
    issues.push(["focus-scroll-overflow", focusOverlay.scrollWidth, focusOverlay.clientWidth]);
  }
  const img = document.getElementById("focus-avatar");
  const frame = document.getElementById("focus-avatar-frame");
  if (img && frame) {
    const ir = img.getBoundingClientRect();
    const fr = frame.getBoundingClientRect();
    if (ir.left < fr.left - 1 || ir.right > fr.right + 1 || ir.top < fr.top - 1 || ir.bottom > fr.bottom + 1) {
      issues.push(["portrait-escapes-frame", ir, fr]);
    }
  }
  for (let i = 0; i < boxes.length; i += 1) {
    for (let j = i + 1; j < boxes.length; j += 1) {
      const [s1, a] = boxes[i];
      const [s2, b] = boxes[j];
      const overlap = Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1
        && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1;
      if (overlap) issues.push(["overlap", s1, s2]);
    }
  }
  return issues;
}"""


def _connect(app: AppHarness) -> None:
    app.page.wait_for_function("() => window.__rtc.latest() !== null", timeout=8_000)
    app.open_channel()
    app.drive("connected")


def _assert_focus_contained(
    page: Page,
    *,
    include_reflection: bool = False,
    expect_prompt: bool = True,
    viewports: tuple[tuple[int, int], ...] | None = None,
) -> None:
    selectors = ["#focus-exit", "#focus-avatar-frame"]
    if expect_prompt:
        selectors.append("#focus-presence")
    if include_reflection:
        selectors.append("#focus-reflection")
    assert page.locator("#focus-hint").count() == 0
    assert page.locator("#focus-mode #recording-cue").count() == 0
    sizes = viewports or tuple((w, 780) for w in PHONE_WIDTHS)
    for width, height in sizes:
        page.set_viewport_size({"width": width, "height": height})
        issues = cast("list[object]", page.evaluate(_LAYOUT_CHECK, selectors))
        assert issues == [], ((width, height), issues)
        if include_reflection:
            btn_issues = cast(
                "list[object]",
                page.evaluate(
                    """() => {
                      const card = document.getElementById('focus-reflection');
                      if (!card) return [['missing-card']];
                      const cr = card.getBoundingClientRect();
                      const out = [];
                      for (const btn of card.querySelectorAll('button')) {
                        const r = btn.getBoundingClientRect();
                        if (r.height < 44 - 0.5) out.push(['short-btn', btn.dataset.reflectionAction, r.height]);
                        if (r.left < cr.left - 1 || r.right > cr.right + 1 || r.top < cr.top - 1 || r.bottom > cr.bottom + 1) {
                          out.push(['btn-outside-card', btn.dataset.reflectionAction, r, cr]);
                        }
                      }
                      return out;
                    }"""
                ),
            )
            assert btn_issues == [], ((width, height), btn_issues)


def test_only_hands_free_button_opens_fullscreen_portrait_view(app: AppHarness) -> None:
    """Clicking the home portrait or top selector chip never opens #focus-mode or hands-free."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    _allow_synthetic_microphone(app)

    portrait = page.locator("#avatar-frame")
    expect(portrait).to_be_visible()
    assert portrait.get_attribute("role") is None
    assert portrait.get_attribute("tabindex") is None

    # Clicking or pressing keys on the centered home portrait does nothing.
    portrait.click()
    page.keyboard.press("Enter")
    page.keyboard.press(" ")
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")

    # Clicking the top companion selector chip opens the picker sheet, never focus mode/hands-free.
    page.locator("#avatar-pick").click()
    expect(page.locator(".sheet.show")).to_be_visible()
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")
    page.locator(".sheet.show button.opt.ghost").click()
    expect(page.locator(".sheet.show")).to_be_hidden()

    # Tapping the hands-free button opens #focus-mode and turns hands-free ON.
    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    _assert_focus_contained(page, expect_prompt=False)
    _connect(app)
    expect(page.locator("#focus-avatar-frame")).to_have_attribute("data-presence", "listening")
    _assert_focus_contained(page, expect_prompt=True)


@pytest.mark.parametrize("how", ["button", "Escape"])
def test_exiting_empty_hands_free_keeps_home_portrait_never_blank_screen(
    app: AppHarness, how: str
) -> None:
    """Fresh app -> tap ∞ -> WebRTC connects (conversation-active) -> exit -> centered portrait stays visible."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    _allow_synthetic_microphone(app)

    # Tapping ∞ on fresh home screen immediately opens fullscreen portrait listening view.
    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    _connect(app)
    page.wait_for_function(
        "() => document.documentElement.classList.contains('conversation-active')",
        timeout=5_000,
    )

    # Close without exchanging any messages.
    if how == "Escape":
        page.keyboard.press("Escape")
    else:
        page.locator("#focus-exit").click()

    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")

    # Because #chat is empty, the centered welcome portrait and talk hint MUST stay visible
    # (never collapsing to a blank black screen!).
    for width in PHONE_WIDTHS:
        page.set_viewport_size({"width": width, "height": 780})
        page.wait_for_timeout(150)
        box = page.locator("#avatar-frame").bounding_box()
        assert box is not None, width
        assert box["height"] >= 140, (width, box)
        assert box["width"] >= 140, (width, box)
        expect(page.locator("#avatar")).to_be_visible()
        expect(page.locator("#talk-hint")).to_be_visible()


def test_hands_free_exchanged_messages_appear_in_chat_after_closing_and_reentry_works(
    app: AppHarness,
) -> None:
    """Messages spoken/replied during hands-free appear in #chat on exit, and tapping ∞ mid-chat re-enters."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    _allow_synthetic_microphone(app)

    # 1. Start hands-free from the fresh home screen.
    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    _connect(app)

    # 2. Simulate an exchanged turn while fullscreen portrait mode is open.
    app.receive({"type": "transcript", "role": "user", "text": "Testing hands-free mode"})
    app.receive({"type": "transcript", "role": "assistant", "text": "I hear you clearly."})

    # 3. Exit fullscreen hands-free -> hands-free OFF, chat shows exchanged bubbles, portrait collapsed.
    page.locator("#focus-exit").click()
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")
    expect(page.locator("#chat .msg.user")).to_contain_text("Testing hands-free mode")
    expect(page.locator("#chat .msg.assistant")).to_contain_text("I hear you clearly.")
    page.wait_for_function(
        "() => document.querySelector('.companion-portrait').getBoundingClientRect().height < 8",
        timeout=4_000,
    )

    # 4. Mid-conversation: tapping ∞ again re-opens fullscreen portrait listening view.
    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    _assert_focus_contained(page)

    # 5. Closing via Escape turns hands-free OFF and returns to the chat transcript.
    page.keyboard.press("Escape")
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")
    expect(page.locator("#chat .msg.assistant")).to_contain_text("I hear you clearly.")


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_hands_free_fullscreen_hides_recording_dot_without_layout_shift_and_delivers_speech_whole(
    app: AppHarness, producer: str
) -> None:
    """Speaking in fullscreen hands-free never shows the red recording dot or shifts layout, and delivers audio whole."""
    page = app.page
    if page.context.browser is not None and page.context.browser.browser_type.name != "chromium":
        pytest.skip("ramp microphone AudioWorklet/MSTP synthesis runs on Chromium")
    page.set_viewport_size({"width": 390, "height": 844})
    deliveries = _Deliveries(app)
    if producer == "worklet":
        simulate_default_audio_rate(app, 16_000)
    open_ramp_microphone(app, producer, in_capture_context=producer == "worklet")
    speak_in_band(app)

    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    _connect(app)
    page.wait_for_function(
        "kind => captureGraph?.kind === kind && captureSource !== null && micTrack?.enabled",
        arg=producer,
        timeout=8_000,
    )
    page.wait_for_timeout(800)

    before_frame = page.locator("#focus-avatar-frame").bounding_box()
    before_slot = page.locator(".focus-presence-slot").bounding_box()
    assert before_frame is not None
    assert before_slot is not None

    # Start speaking -> capture runs, red recording dot stays out of #focus-mode,
    # portrait & reserved slot stay completely still (no layout displacement), and
    # active capturing hides the idle prompt into sr-only while lighting the ring.
    play(app, SPOKEN, 0)
    page.wait_for_function("() => window.Turn.state === 'capturing'", timeout=5_000)
    assert page.locator("#focus-mode #recording-cue").count() == 0
    assert page.evaluate(
        "() => document.getElementById('composer').contains(document.getElementById('recording-cue'))"
    )
    expect(page.locator("#focus-avatar-frame")).to_have_attribute("data-presence", "capturing")
    assert page.evaluate("() => document.getElementById('focus-presence').classList.contains('sr-only')")
    after_frame = page.locator("#focus-avatar-frame").bounding_box()
    after_slot = page.locator(".focus-presence-slot").bounding_box()
    assert after_frame is not None
    assert after_slot is not None
    assert abs(after_frame["y"] - before_frame["y"]) < 1.0, (before_frame, after_frame)
    assert abs(after_slot["y"] - before_slot["y"]) < 1.0, (before_slot, after_slot)
    _assert_focus_contained(page, expect_prompt=False)

    # Wait for turn to finish and verify audio delivered whole.
    for _ in range(60):
        turns = [*wire_turns(app).values(), *(b for _, b in deliveries.posted)]
        if turns:
            break
        page.wait_for_timeout(100)
    turns = [*wire_turns(app).values()]
    assert [ramp_span(decode_speech_band(t)) for t in turns if t] == [(1, SPOKEN, True)]

    # Exiting turns hands-free off and keeps #recording-cue in #composer.
    page.locator("#focus-exit").click()
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")
    assert page.evaluate(
        "() => document.getElementById('composer').contains(document.getElementById('recording-cue'))"
    )


@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_hands_free_view_has_no_subtitle_or_focus_jargon_across_locales(
    app: AppHarness, locale: str
) -> None:
    """No redundant #focus-hint subtitle and no 'focus/enfoque/foco' technical jargon in ARIA labels."""
    page = app.page
    _allow_synthetic_microphone(app)
    page.evaluate("loc => window.I18n.setLocale(loc)", locale)

    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    assert page.locator("#focus-hint").count() == 0
    assert page.locator("#focus-mode").get_attribute("aria-describedby") is None

    dialog_label = (page.locator("#focus-mode").get_attribute("aria-label") or "").strip()
    exit_label = (page.locator("#focus-exit").get_attribute("aria-label") or "").strip()
    assert dialog_label
    assert exit_label
    for label in (dialog_label, exit_label):
        low = label.lower()
        for jargon in ("focus", "enfoque", "foco", "tap", "toca", "toque"):
            assert jargon not in low, (locale, label)


def _sample_reflection(ref_id: str = "ref-hf-1") -> dict[str, object]:
    return {
        "id": ref_id,
        "claim_kind": "node",
        "claim_id": 7,
        "state": "delivered",
        "statement_snapshot": "Late-evening calls leave me drained",
        "rendered_text": "You've mentioned feeling drained after late-evening calls lately — does that ring true?",
        "quotes": ["Late calls leave me drained"],
    }


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_hands_free_reflection_card_renders_all_four_buttons_and_layout_fits(
    app: AppHarness, theme: str
) -> None:
    """A live turn with a reflection renders #focus-reflection with all 4 buttons cleanly across themes and widths."""
    page = app.page
    _allow_synthetic_microphone(app)
    page.evaluate("mode => { Appearance.mode = mode; }", theme)
    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    _connect(app)

    expect(page.locator("#focus-reflection")).to_be_hidden()

    ref = _sample_reflection("ref-layout-1")
    app.receive({
        "type": "transcript",
        "role": "assistant",
        "id": 201,
        "text": "I've noticed something in our talks lately.",
        "reflection": ref,
    })

    card = page.locator("#focus-reflection")
    expect(card).to_be_visible()
    expect(card).to_have_attribute("data-reflection-id", "ref-layout-1")
    expect(page.locator("#focus-reflection-text")).to_have_text(str(ref["rendered_text"]))
    buttons = card.locator("button[data-reflection-action]")
    expect(buttons).to_have_count(4)
    actions = buttons.evaluate_all("els => els.map(el => el.dataset.reflectionAction)")
    assert actions == ["snooze", "confirm", "discuss", "never-raise"], actions

    _assert_focus_contained(
        page,
        include_reflection=True,
        viewports=((320, 568), (360, 780), (390, 844), (414, 896), (1366, 633)),
    )

    # Keyboard Tab cycles cleanly from #focus-exit through all 4 reflection buttons and back.
    page.locator("#focus-exit").focus()
    seen_focus: list[str] = []
    for _ in range(5):
        page.keyboard.press("Tab")
        seen_focus.append(
            cast(
                "str",
                page.evaluate(
                    "() => document.activeElement?.dataset?.reflectionAction || document.activeElement?.id || ''"
                ),
            )
        )
    assert seen_focus == ["snooze", "confirm", "discuss", "never-raise", "focus-exit"], seen_focus

    # Closing hands-free without acting clears #focus-reflection and preserves the strip in #chat.
    page.locator("#focus-exit").click()
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(card).to_be_hidden()
    expect(page.locator(".chat-reflection-strip[data-reflection-id='ref-layout-1']")).to_be_visible()


def test_hands_free_reflection_card_actions_resolve_cleanly(app: AppHarness) -> None:
    """All 4 reflection buttons work inside #focus-mode without breaking hands-free."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    _allow_synthetic_microphone(app)

    hits: list[tuple[str, str]] = []

    def _record_insight(route: Route) -> None:
        hits.append((route.request.method, route.request.url))
        route.fulfill(status=200, content_type="application/json", body='{"ok": true}')

    page.route("**/api/insights/**", _record_insight)

    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    _connect(app)

    # 1. "Not now" (snooze) -> POST /snooze, dismisses focus card & chat strip, keeps hands-free ON.
    app.receive({
        "type": "transcript",
        "role": "assistant",
        "id": 301,
        "text": "Reflection one.",
        "reflection": _sample_reflection("ref-snooze"),
    })
    card = page.locator("#focus-reflection")
    expect(card).to_be_visible()
    card.locator("button[data-reflection-action='snooze']").click()
    expect(card).to_be_hidden()
    expect(page.locator("#focus-mode")).to_be_visible()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".chat-reflection-strip[data-reflection-id='ref-snooze']")).to_have_count(0)
    assert any(m == "POST" and "/api/insights/ref-snooze/snooze" in u for m, u in hits), hits

    # 2. "Not sure, let's talk about it" (discuss) -> dismisses card in place WITHOUT /discuss,
    #    stays in hands-free, leaves chat strip intact, and ignores duplicate turn refresh.
    ref_discuss = _sample_reflection("ref-discuss")
    app.receive({
        "type": "transcript",
        "role": "assistant",
        "id": 302,
        "text": "Reflection two.",
        "reflection": ref_discuss,
    })
    expect(card).to_be_visible()
    card.locator("button[data-reflection-action='discuss']").click()
    expect(card).to_be_hidden()
    expect(page.locator("#focus-mode")).to_be_visible()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    assert not any("/api/insights/ref-discuss/discuss" in u for _, u in hits), hits
    assert page.locator(".chat-reflection-strip[data-reflection-id='ref-discuss']").count() == 1
    # Re-delivering the same turn (e.g. delta sync) must not re-pop the dismissed card.
    app.receive({
        "type": "transcript",
        "role": "assistant",
        "id": 302,
        "text": "Reflection two.",
        "reflection": ref_discuss,
    })
    expect(card).to_be_hidden()

    # 3. "Never bring this up again" (never-raise) -> confirm sheet opens above #focus-mode;
    #    Escape cancels ONLY the sheet (leaving #focus-mode & card open); confirming calls /never-raise.
    app.receive({
        "type": "transcript",
        "role": "assistant",
        "id": 303,
        "text": "Reflection three.",
        "reflection": _sample_reflection("ref-never"),
    })
    expect(card).to_be_visible()
    card.locator("button[data-reflection-action='never-raise']").click()
    expect(page.locator(".sheet.show")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator(".sheet.show")).to_be_hidden()
    expect(page.locator("#focus-mode")).to_be_visible()
    expect(card).to_be_visible()
    assert not any("/api/insights/ref-never/never-raise" in u for _, u in hits), hits

    card.locator("button[data-reflection-action='never-raise']").click()
    expect(page.locator(".sheet.show")).to_be_visible()
    page.locator(".sheet.show button.opt.danger").click()
    expect(card).to_be_hidden()
    expect(page.locator("#focus-mode")).to_be_visible()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "true")
    expect(page.locator(".chat-reflection-strip[data-reflection-id='ref-never']")).to_have_count(0)
    assert any(m == "POST" and "/api/insights/ref-never/never-raise" in u for m, u in hits), hits

    # 4. "Yeah, makes sense" (confirm) -> POST /confirm, clears card & chat strip, shows toast;
    #    tapping "See how I noted it" closes #focus-mode (hands-free OFF) and opens Memory.
    app.receive({
        "type": "transcript",
        "role": "assistant",
        "id": 304,
        "text": "Reflection four.",
        "reflection": _sample_reflection("ref-confirm"),
    })
    expect(card).to_be_visible()
    card.locator("button[data-reflection-action='confirm']").click()
    expect(card).to_be_hidden()
    expect(page.locator("#focus-mode")).to_be_visible()
    expect(page.locator(".chat-reflection-strip[data-reflection-id='ref-confirm']")).to_have_count(0)
    assert any(m == "POST" and "/api/insights/ref-confirm/confirm" in u for m, u in hits), hits

    toast_action = page.locator(".toast button").first
    expect(toast_action).to_be_visible()
    toast_action.click()
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false")
    expect(page.locator("#model-workspace")).to_be_visible()


def test_hands_free_mic_denial_closes_fullscreen_and_surfaces_notice_for_typing(
    app: AppHarness,
) -> None:
    """If the microphone is denied on tapping ∞, #focus-mode closes and the notice shows above the dock."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    app.refuse_microphone("NotAllowedError")

    page.locator("#hands-free").click()
    expect(page.locator("#hands-free")).to_have_attribute("aria-pressed", "false", timeout=5_000)
    expect(page.locator("#focus-mode")).to_be_hidden()
    expect(page.locator("#microphone-notice")).to_be_visible()
    assert page.evaluate(
        "() => document.getElementById('composer').contains(document.getElementById('microphone-notice'))"
    )
    expect(page.locator("#avatar-frame")).to_be_visible()
    expect(page.locator("#text-toggle")).to_be_visible()


def test_hands_free_shows_prompt_only_when_waiting_and_capturing_overrides_thinking(
    app: AppHarness,
) -> None:
    """Normal mode shows 'Ready to listen' only when waiting; active states are ring cues, and capturing overrides thinking."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    _allow_synthetic_microphone(app)

    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    _connect(app)

    frame = page.locator("#focus-avatar-frame")
    label = page.locator("#focus-presence")
    expect(frame).to_have_attribute("data-presence", "listening")
    expect(label).to_have_text(cast("str", page.evaluate("() => I18n.t('presenceListening')")))
    assert not page.evaluate("() => document.getElementById('focus-presence').classList.contains('sr-only')")

    waiting_frame_box = frame.bounding_box()
    assert waiting_frame_box is not None

    # 1. Server is thinking while user is silent -> pure ring cue (no visible text, no portrait jump).
    page.evaluate("() => window.Companion.setServerPresence('thinking')")
    expect(frame).to_have_attribute("data-presence", "thinking")
    assert page.evaluate("() => document.getElementById('focus-presence').classList.contains('sr-only')")
    thinking_box = label.bounding_box()
    assert thinking_box is not None
    assert thinking_box["width"] <= 2, thinking_box
    assert thinking_box["height"] <= 2, thinking_box
    thinking_frame_box = frame.bounding_box()
    assert thinking_frame_box is not None
    assert abs(thinking_frame_box["y"] - waiting_frame_box["y"]) < 1.0, (waiting_frame_box, thinking_frame_box)

    # 2. Split utterance: user starts speaking while server is STILL 'thinking' ->
    #    capturing MUST override thinking with a voice-reactive ring (not stuck on thinking!).
    page.evaluate(
        "() => { if (typeof stopMicLevel === 'function') stopMicLevel(); window.Turn.capture(); window.Companion.setMicLevel(0.7); }"
    )
    expect(frame).to_have_attribute("data-presence", "capturing")
    assert page.evaluate("() => document.getElementById('focus-presence').classList.contains('sr-only')")
    page.wait_for_function(
        """() => {
          const t = getComputedStyle(document.getElementById('focus-avatar-frame'), '::before').transform;
          const m = t && t.match(/matrix\\(([^,]+),/);
          return Boolean(m && parseFloat(m[1]) > 1.05);
        }""",
        timeout=2_000,
    )
    capturing_frame_box = frame.bounding_box()
    assert capturing_frame_box is not None
    assert abs(capturing_frame_box["y"] - waiting_frame_box["y"]) < 1.0, (waiting_frame_box, capturing_frame_box)

    # 3. Debug mode surfaces the exact active state words visibly.
    page.evaluate("() => { document.documentElement.dataset.voiceDebug = 'true'; }")
    expect(label).to_have_text(cast("str", page.evaluate("() => I18n.t('presenceHearing')")))
    debug_box = label.bounding_box()
    assert debug_box is not None
    assert debug_box["width"] > 30, debug_box
    assert debug_box["height"] > 14, debug_box

    page.evaluate("() => { window.Turn.reset(); window.Companion.setMicLevel(0); }")
    expect(frame).to_have_attribute("data-presence", "thinking")
    expect(label).to_have_text(cast("str", page.evaluate("() => I18n.t('presenceThinking')")))

    page.evaluate("() => window.Companion.setServerPresence('speaking')")
    expect(frame).to_have_attribute("data-presence", "speaking")
    expect(label).to_have_text(cast("str", page.evaluate("() => I18n.t('presenceSpeaking')")))

    # Turning debug mode back off hides active state text again while keeping 'speaking' ring.
    page.evaluate("() => { document.documentElement.dataset.voiceDebug = 'false'; }")
    speaking_box = label.bounding_box()
    assert speaking_box is not None
    assert speaking_box["width"] <= 2, speaking_box
    assert speaking_box["height"] <= 2, speaking_box

    # Returning to idle listening restores the single calm 'Ready to listen' prompt visibly.
    page.evaluate("() => window.Companion.setServerPresence('listening')")
    expect(frame).to_have_attribute("data-presence", "listening")
    assert not page.evaluate("() => document.getElementById('focus-presence').classList.contains('sr-only')")
    restored_box = label.bounding_box()
    assert restored_box is not None
    assert restored_box["width"] > 30, restored_box
    assert restored_box["height"] > 14, restored_box


@pytest.mark.parametrize(
    ("locale", "luna_ready", "luna_listen", "nico_ready", "nico_listen"),
    [
        ("pt", "Pronta", "Pronta para ouvir", "Pronto", "Pronto para ouvir"),
        ("es", "Lista", "Lista para escuchar", "Listo", "Listo para escuchar"),
        ("en", "Ready", "Ready to listen", "Ready", "Ready to listen"),
    ],
)
def test_presence_and_hands_free_copy_matches_companion_gender_in_pt_and_es(
    app: AppHarness,
    locale: str,
    luna_ready: str,
    luna_listen: str,
    nico_ready: str,
    nico_listen: str,
) -> None:
    """Nico uses masculine PT/ES presence & hands-free copy; Luna keeps feminine copy."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    _allow_synthetic_microphone(app)
    page.evaluate("(loc) => window.I18n.setLocale(loc)", locale)

    # Luna (default): offline -> Ready; hands-free listening -> Ready to listen.
    page.evaluate("async () => { await window.Companion.showConversationPersona('luna'); }")
    page.evaluate("() => window.Companion.setPresence('offline')")
    expect(page.locator("#presence-label")).to_have_text(luna_ready)
    expect(page.locator("#focus-presence")).to_have_text(luna_ready)

    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    _connect(app)
    expect(page.locator("#presence-label")).to_have_text(luna_listen)
    expect(page.locator("#focus-presence")).to_have_text(luna_listen)

    # Switching to Nico updates both labels immediately without leaking feminine forms.
    page.evaluate("async () => { await window.Companion.showConversationPersona('nico'); }")
    expect(page.locator("#presence-label")).to_have_text(nico_listen)
    expect(page.locator("#focus-presence")).to_have_text(nico_listen)

    # Re-applying UI locale while Nico is active preserves masculine forms (data-i18n synced).
    page.evaluate("(loc) => window.I18n.setLocale(loc)", locale)
    expect(page.locator("#presence-label")).to_have_text(nico_listen)
    expect(page.locator("#focus-presence")).to_have_text(nico_listen)

    page.locator("#focus-exit").click()
    page.evaluate("() => window.Transport.reset()")
    page.evaluate("() => window.Companion.setPresence('offline')")
    expect(page.locator("#presence-label")).to_have_text(nico_ready)
    expect(page.locator("#focus-presence")).to_have_text(nico_ready)
