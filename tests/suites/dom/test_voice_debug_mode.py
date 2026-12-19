"""Voice pipeline notices are words only for the owner who asks for them.

Owner request, 2026-12-08: the chat filled with "Voice message — sending…", "received,
transcribing", "No sound heard." and the like. Off by default, a voice turn in flight shows three
calm dots in its bubble and a notice the user cannot act on shows as a brief cue on the mic, its
words kept for screen readers. "Debug notices" in the "…" menu brings every word back, for
dogfooding and bug reports. Errors the user must act on stay in words either way.
"""

from __future__ import annotations

from typing import cast

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness, wait_for_client
from tests.suites.dom.test_voice_turn_terminal_disposition import (
    VOICE_MESSAGE_UNHEARD,
    _capture_turn,  # pyright: ignore[reportPrivateUsage]
    _reject_turn,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

_PENDING = "#chat .msg[data-voice-pending]"
_MODE = "() => document.documentElement.dataset.voiceDebug"
_STORED = "() => localStorage.getItem('voiceDebugNotices')"

_NOTICES = {
    "voiceCaptureFailed": "() => showAudioTurnCaptureFailedNotice()",
    "voiceNoSound": "() => showAudioTurnNoSoundNotice()",
    "voicePressStillHeld": "() => showAudioTurnPressStillHeldNotice()",
}

# Every bubble in #chat the user can see, by its words.
_SHOWN = """() => [...document.querySelectorAll('#chat .msg')]
    .filter((el) => el.checkVisibility())
    .map((el) => el.textContent.trim())"""

_BOX = """(el) => { const r = el.getBoundingClientRect();
    return {left: r.left, right: r.right, top: r.top, bottom: r.bottom,
            width: r.width, height: r.height}; }"""

_OVERFLOW = """() => {
    const root = document.documentElement;
    const chat = document.getElementById('chat').getBoundingClientRect();
    const out = [];
    for (const el of document.querySelectorAll('#chat .msg, #chat .voice-status-dots')) {
      if (!el.checkVisibility()) continue;
      const r = el.getBoundingClientRect();
      const box = (el.classList.contains('msg') ? chat
        : el.closest('.msg').getBoundingClientRect());
      if (r.left < box.left - 0.5 || r.right > box.right + 0.5) out.push(el.className);
    }
    return {scroll: root.scrollWidth, client: root.clientWidth, out};
}"""


def _text(app: AppHarness, key: str) -> str:
    return cast("str", app.page.evaluate("(key) => I18n.t(key)", key))


def _turn_debug_notices_on(app: AppHarness) -> None:
    app.page.locator("#more").click()
    sheet = app.page.locator(".sheet.show")
    sheet.get_by_role("button", name="Debug notices").click()
    expect(sheet.get_by_text(_text(app, "debugNoticesDesc"))).to_be_visible()
    expect(
        sheet.get_by_role("menuitemradio", name="Off", exact=True)
    ).to_have_attribute("aria-checked", "true")
    sheet.get_by_role("menuitemradio", name="On", exact=True).click()
    # Picking a sub-sheet option returns to the parent More sheet with the updated value.
    expect(sheet.locator("button.opt[data-id='debug'] .ov")).to_have_text("On")
    app.page.keyboard.press("Escape")
    expect(app.page.locator(".sheet.show")).to_have_count(0)


def _assert_no_overflow(app: AppHarness) -> None:
    layout = cast("dict[str, object]", app.page.evaluate(_OVERFLOW))
    assert cast("int", layout["scroll"]) <= cast("int", layout["client"]), layout
    assert layout["out"] == [], layout


def test_debug_notices_are_off_by_default(app: AppHarness) -> None:
    assert app.page.evaluate(_STORED) is None
    assert app.page.evaluate(_MODE) == "false"


def test_off_a_pending_voice_turn_shows_dots_and_keeps_its_words_for_screen_readers(
    app: AppHarness,
) -> None:
    _capture_turn(app)
    bubble = app.page.locator(_PENDING)
    expect(bubble).to_have_count(1)
    sending = _text(app, "voiceMessageSending")
    assert bubble.text_content() == sending, (
        "the bubble lost the words a screen reader reads"
    )
    dots = bubble.locator(".voice-status-dots")
    expect(dots).to_be_visible()
    assert dots.get_attribute("aria-hidden") == "true"
    assert dots.locator("span").count() == 3
    words = bubble.locator(".voice-status-text")
    assert words.text_content() == sending
    box = cast("dict[str, float]", words.evaluate(_BOX))
    assert box["width"] <= 1, f"the status words are on screen: {box}"
    assert box["height"] <= 1, f"the status words are on screen: {box}"
    assert sending in bubble.aria_snapshot(), (
        "the status words left the accessibility tree"
    )
    outer = cast("dict[str, float]", bubble.evaluate(_BOX))
    inner = cast("dict[str, float]", dots.evaluate(_BOX))
    for low, high in (("left", "right"), ("top", "bottom")):
        assert outer[low] <= inner[low], (outer, inner)
        assert inner[high] <= outer[high], (outer, inner)


def test_off_the_dots_hold_still_under_reduced_motion(app: AppHarness) -> None:
    app.page.emulate_media(reduced_motion="reduce")
    _capture_turn(app)
    names = app.page.locator(f"{_PENDING} .voice-status-dots > span").evaluate_all(
        "(dots) => dots.map((dot) => getComputedStyle(dot).animationName)"
    )
    assert names == ["none", "none", "none"], names


@pytest.mark.parametrize("key", sorted(_NOTICES))
def test_off_a_diagnostic_notice_is_a_cue_not_a_bubble(
    app: AppHarness, key: str
) -> None:
    app.page.evaluate(_NOTICES[key])
    text = _text(app, key)
    assert not any(text in shown for shown in app.page.evaluate(_SHOWN)), (
        f"{key} was drawn in the chat with Debug notices off"
    )
    assert text not in app.page.locator("#chat").inner_text()
    expect(app.page.locator("#voice-cue-status")).to_have_text(text)
    assert app.page.locator("#voice-cue-status").get_attribute("role") == "status"
    assert app.page.evaluate("() => document.documentElement.dataset.voiceCue"), (
        "no visual cue for the notice"
    )


def test_off_an_unheard_voice_message_is_a_cue_not_a_bubble(app: AppHarness) -> None:
    turn_id = _capture_turn(app)
    _reject_turn(app, turn_id)
    assert app.page.locator(_PENDING).count() == 0
    assert not any(
        VOICE_MESSAGE_UNHEARD in shown for shown in app.page.evaluate(_SHOWN)
    )
    expect(app.page.locator("#voice-cue-status")).to_have_text(VOICE_MESSAGE_UNHEARD)
    assert app.page.evaluate("() => document.documentElement.dataset.voiceCue")


def test_off_actionable_errors_stay_in_words(app: AppHarness) -> None:
    turn_id = _capture_turn(app)
    app.page.evaluate("() => showAudioTurnCaptureFailedNotice('microphoneNoAudio')")
    no_audio = _text(app, "microphoneNoAudio")
    assert any(no_audio in shown for shown in app.page.evaluate(_SHOWN)), (
        "the microphone failure the user must fix was hidden"
    )
    app.page.evaluate(
        "(id) => { noteAudioTurnReceived(id); settleUndeliveredAudioTurn(id); }",
        turn_id,
    )
    note = app.page.locator("#chat .msg[data-voice-undelivered]")
    expect(note).to_be_visible()
    expect(note).to_contain_text(_text(app, "voiceMessageNotAnswered"))
    expect(
        note.get_by_role("button", name=_text(app, "voiceMessageRetrySend"))
    ).to_be_visible()


def test_on_from_the_menu_persists_and_shows_every_word(app: AppHarness) -> None:
    _turn_debug_notices_on(app)
    assert app.page.evaluate(_STORED) == "on"
    assert app.page.evaluate(_MODE) == "true"
    app.reopen()
    assert app.page.evaluate(_MODE) == "true", "Debug notices did not survive a reload"

    _capture_turn(app)
    bubble = app.page.locator(_PENDING)
    sending = _text(app, "voiceMessageSending")
    expect(bubble.locator(".voice-status-text")).to_be_visible()
    expect(bubble.locator(".voice-status-dots")).to_be_hidden()
    assert bubble.inner_text().strip() == sending

    for key, show in _NOTICES.items():
        app.page.evaluate(show)
        text = _text(app, key)
        assert any(text in shown for shown in app.page.evaluate(_SHOWN)), (
            f"{key} was not drawn with Debug notices on"
        )


def test_the_query_flag_turns_debug_on_for_the_session_only(app: AppHarness) -> None:
    app.page.goto(app.page.url.split("?")[0] + "?debug=1")
    wait_for_client(app.page)
    assert app.page.evaluate(_MODE) == "true"
    assert app.page.evaluate(_STORED) is None


@pytest.mark.parametrize("width", [320, 360, 414, 1280])
@pytest.mark.parametrize("debug", [False, True], ids=["off", "on"])
def test_no_horizontal_overflow(app: AppHarness, debug: bool, width: int) -> None:
    app.page.set_viewport_size({"width": width, "height": 800})
    if debug:
        app.page.evaluate("() => setVoiceDebugNotices(true)")
    _capture_turn(app)
    for show in _NOTICES.values():
        app.page.evaluate(show)
    app.page.evaluate("() => showAudioTurnCaptureFailedNotice('microphoneNoAudio')")
    _assert_no_overflow(app)


# Sign out, at the foot of the same menu, only for a signed-in account.
_SIGNED_IN: dict[str, object] = {
    "mode": "required",
    "signed_in": True,
    "locked": False,
    "pin_set": True,
    "passkeys": 0,
    "recently_unlocked": True,
    "lock_after_seconds": 300,
}


def _load_the_account_gate(app: AppHarness, me: dict[str, object]) -> None:
    app.api["/api/auth/me"] = me
    app.api["/api/auth/presence"] = me
    app.api["/api/auth/sign-out"] = {"signed_out": True}
    app.page.add_script_tag(url="/ui/account-gate.js")
    app.page.wait_for_function("() => window.TherapyAccountGate?.settled === true")


def _menu_items(app: AppHarness) -> list[str]:
    app.page.locator("#more").click()
    sheet = app.page.locator(".sheet.show")
    expect(sheet).to_be_visible()
    return [
        (label or "").strip()
        for label in sheet.locator("button.opt:not(.ghost) .ot").all_text_contents()
    ]


def test_sign_out_is_the_last_item_and_signs_out_when_signed_in(
    app: AppHarness,
) -> None:
    _load_the_account_gate(app, _SIGNED_IN)
    items = _menu_items(app)
    assert items[-1] == "Sign out", items
    sheet = app.page.locator(".sheet.show")
    with app.page.expect_request(
        lambda request: (
            request.url.endswith("/api/auth/sign-out") and request.method == "POST"
        )
    ):
        sheet.get_by_role("button", name="Sign out").click()
    app.page.wait_for_url("**/signin.html")


def test_a_failed_sign_out_says_so_and_stays(app: AppHarness) -> None:
    _load_the_account_gate(app, _SIGNED_IN)
    app.break_endpoint("/api/auth/sign-out")
    _menu_items(app)
    app.page.locator(".sheet.show").get_by_role("button", name="Sign out").click()
    expect(app.page.get_by_text(_text(app, "requestFailed"))).to_be_visible()
    assert not app.page.url.endswith("/signin.html")


@pytest.mark.parametrize("gate", ["no-accounts", "legacy"])
def test_no_sign_out_without_accounts(app: AppHarness, gate: str) -> None:
    if gate == "legacy":
        _load_the_account_gate(app, {"mode": "legacy"})
    assert "Sign out" not in _menu_items(app)
