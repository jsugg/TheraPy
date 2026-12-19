"""The conversation style picker, as the owner reaches it from the More sheet."""

from __future__ import annotations

from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

GET = "/api/preferences"
PUT = "/api/preferences/conversation-style"
STYLES = ["standard", "short_clear", "to_the_point"]
NAMES = {
    "en": {"standard": "Open conversation", "short_clear": "Short and clear", "to_the_point": "Straight to the point"},
    "es": {"standard": "Conversación abierta", "short_clear": "Corto y claro", "to_the_point": "Al grano"},
    "pt": {"standard": "Conversa aberta", "short_clear": "Curto e claro", "to_the_point": "Direto ao ponto"},
}


def _stored(app: AppHarness, style: str) -> None:
    """The server holds `style`; the page learns it the way it does, on load."""
    body: dict[str, object] = {"conversation_style": style, "styles": STYLES}
    app.api[GET] = body
    app.api[PUT] = body
    app.reopen()


def _open_more(app: AppHarness) -> None:
    if not app.page.locator(".sheet.show button.opt[data-id='style']").is_visible():
        app.page.click("#more")
    app.page.wait_for_selector(".sheet.show button.opt[data-id='style']", timeout=4000)


def _row_value(app: AppHarness) -> str | None:
    _open_more(app)
    value = cast(str | None, app.page.evaluate(
        """() => document.querySelector(".sheet.show button.opt[data-id='style'] .ov")?.textContent ?? null"""
    ))
    app.page.keyboard.press("Escape")
    app.page.wait_for_selector(".sheet.show", state="detached", timeout=4000)
    return value


def _open_picker(app: AppHarness) -> None:
    _open_more(app)
    app.page.click(".sheet.show button.opt[data-id='style']")
    app.page.wait_for_selector(".sheet.show button.opt[data-id='short_clear']", timeout=4000)


def _choose(app: AppHarness, style: str) -> None:
    _open_picker(app)
    app.page.click(f".sheet.show button.opt[data-id='{style}']")


def _style_messages(app: AppHarness) -> list[dict[str, object]]:
    return [m for m in app.sent_on_every_peer() if m.get("type") == "conversation_style"]


def _live_channel(app: AppHarness) -> None:
    app.start_conversation()
    app.drive("connected")
    app.open_channel()


def test_a_failed_read_leaves_the_row_blank(app: AppHarness) -> None:
    """Nothing in the lane answers the read: the row must not invent a style."""
    assert _row_value(app) is None


def test_the_row_names_the_stored_style(app: AppHarness) -> None:
    _stored(app, "short_clear")
    assert _row_value(app) == "Short and clear"


def test_a_choice_is_stored_before_the_call_is_told(app: AppHarness) -> None:
    _stored(app, "standard")
    _live_channel(app)
    app.hang(PUT)

    _choose(app, "short_clear")
    app.page.wait_for_function("() => conversationStylePending === 1", timeout=4000)
    assert _style_messages(app) == [{"type": "conversation_style", "style": "standard"}], (
        "the call heard of the style before the server had stored it"
    )

    app.answer_held(PUT, {"conversation_style": "short_clear", "styles": STYLES})
    app.page.wait_for_function("() => conversationStylePending === 0", timeout=4000)
    assert _style_messages(app)[-1] == {"type": "conversation_style", "style": "short_clear"}
    assert _row_value(app) == "Short and clear"
    assert "short_clear" not in cast(str, app.page.evaluate("() => JSON.stringify(localStorage)"))


def test_choosing_the_current_style_sends_nothing(app: AppHarness) -> None:
    _stored(app, "to_the_point")
    app.hang(PUT)
    _choose(app, "to_the_point")
    assert app.page.evaluate("() => conversationStylePending") == 0
    assert PUT not in app.held


def test_a_failed_write_reverts_and_says_so(app: AppHarness) -> None:
    _stored(app, "standard")
    _live_channel(app)
    app.break_endpoint(PUT)

    _choose(app, "short_clear")
    app.page.wait_for_function("() => conversationStylePending === 0", timeout=4000)

    app.page.wait_for_selector(".toast[data-notice='request-failed']", timeout=4000)
    assert app.page.inner_text(".toast[data-notice='request-failed'] .msg") == (
        "That action did not finish. Try again."
    )
    assert _row_value(app) == "Open conversation"
    assert [m["style"] for m in _style_messages(app)] == ["standard"]


@pytest.mark.fake_clock
def test_the_style_is_sent_again_on_every_new_channel(app: AppHarness) -> None:
    _stored(app, "short_clear")
    _live_channel(app)
    assert _style_messages(app) == [{"type": "conversation_style", "style": "short_clear"}]

    before = cast(int, app.page.evaluate("() => window.__rtc.peers.length"))
    app.drive("failed")
    app.page.wait_for_function("() => window.Reconnect.recovering === true", timeout=1000)
    app.fast_forward(cast(float, app.page.evaluate("() => window.Reconnect.DELAYS_MS[0]")) / 1000)
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count", arg=before, timeout=8000
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()

    assert {"type": "conversation_style", "style": "short_clear"} in app.sent(), (
        "the new channel never heard the style"
    )


@pytest.mark.parametrize("width", [320, 360, 414])
@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_every_option_fits_inside_its_own_button(
    app: AppHarness, width: int, locale: str
) -> None:
    _stored(app, "short_clear")
    app.page.set_viewport_size({"width": width, "height": 844})
    app.page.evaluate("(l) => window.I18n.setLocale(l)", locale)

    _open_more(app)
    issues = _overflow(app, "button.opt[data-id='style']")
    app.page.keyboard.press("Escape")
    app.page.wait_for_selector(".sheet.show", state="detached", timeout=4000)

    _open_picker(app)
    labels = cast(list[str], app.page.evaluate(
        """() => [...document.querySelectorAll(".sheet.show button.opt .ot")].map((e) => e.textContent)"""
    ))
    assert labels == [NAMES[locale][style] for style in STYLES]
    issues += _overflow(app, "button.opt")
    selected = app.page.get_attribute(".sheet.show button.opt[data-id='short_clear']", "aria-checked")
    assert selected == "true"
    assert not issues, f"{locale} at {width}px: {issues}"


def _overflow(app: AppHarness, buttons: str) -> list[str]:
    """Each text span inside its own button, the button inside the sheet, no clipping."""
    return cast(list[str], app.page.evaluate(
        """(selector) => {
            const issues = [];
            const sheet = document.querySelector(".sheet.show");
            const bounds = sheet.getBoundingClientRect();
            for (const button of sheet.querySelectorAll(selector)) {
                const box = button.getBoundingClientRect();
                if (box.left < bounds.left - 0.5 || box.right > bounds.right + 0.5) {
                    issues.push(`${button.dataset.id} leaves the sheet`);
                }
                for (const span of button.querySelectorAll("span")) {
                    const inner = span.getBoundingClientRect();
                    if (inner.left < box.left - 0.5 || inner.right > box.right + 0.5
                        || inner.top < box.top - 0.5 || inner.bottom > box.bottom + 0.5) {
                        issues.push(`${button.dataset.id} .${span.className} leaves its button`);
                    }
                    if (span.scrollWidth > span.clientWidth + 1) {
                        issues.push(`${button.dataset.id} .${span.className} is clipped`);
                    }
                }
            }
            if (document.documentElement.scrollWidth > document.documentElement.clientWidth) {
                issues.push("the page scrolls sideways");
            }
            return issues;
        }""",
        buttons,
    ))


def test_choosing_an_implicit_standard_stores_it_as_an_explicit_preference(app: AppHarness) -> None:
    _stored(app, "standard")
    app.hang(PUT)
    _choose(app, "standard")
    app.page.wait_for_function("() => conversationStylePending === 1", timeout=1500)
    app.answer_held(PUT, {
        "conversation_style": "standard",
        "conversation_style_user_set": True,
    })
    app.page.wait_for_function("() => conversationStylePending === 0")
    _choose(app, "standard")
    assert app.page.evaluate("() => conversationStylePending") == 0
