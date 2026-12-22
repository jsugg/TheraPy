"""Language, shown in full and chosen from the UI.

Two findings the owner reported together. The chat's "switched to" divider mixed
registers: the three reply languages showed as bare codes ("EN") while everything
else showed a full name ("French"). The owner has overruled that split — full
names throughout. The same divider named the language in the *browser's* locale,
not the app's, so a Spanish interface read "cambio a French".

And the interface language, though fully built in `i18n.js` with persistence and a
re-render, had no control anywhere that wrote it — a capability with no switch
attached. It is a separate axis from the reply language on purpose: a Portuguese
interface with English replies is a thing someone may want.

These pin that contract now that it exists.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def _set_ui_locale(app: AppHarness, locale: str) -> None:
    app.page.evaluate("(l) => window.I18n.setLocale(l)", locale)


def _render_divider(app: AppHarness, previous: str, current: str) -> str:
    """Render a real language divider from two turns and read its text.

    Goes through `addMessage`, the path the data channel uses, so the divider is
    built exactly as the owner sees it rather than as a hand-made string.
    """
    return app.page.evaluate(
        """([previous, current]) => {
            const chat = document.getElementById("chat");
            chat.innerHTML = "";
            renderedLanguage = "";               // module state — start clean
            addMessage("assistant", "one", previous);
            addMessage("assistant", "two", current);
            const divider = chat.querySelector(".lang-divider");
            return divider ? divider.textContent : "";
        }""",
        [previous, current],
    )


# --- F13: the divider names languages in full, in the app's own locale ---------


@pytest.mark.parametrize(
    ("code", "name"),
    [
        ("en", "English"),
        ("es", "Spanish"),
        ("pt", "Portuguese"),
        ("fr", "French"),
        ("de", "German"),
    ],
)
def test_every_language_divider_uses_a_full_name(
    app: AppHarness,
    code: str,
    name: str,
) -> None:
    """A pin: every divider uses a full name, not a bare code.

    Parametrised over all five so the fix is held to gaining the three names it
    lacked (en, es, pt) *without* losing the two (fr, de) it already had.
    """
    _set_ui_locale(app, "en")  # pin the expected names against the test browser
    previous = "es" if code != "es" else "en"
    text = _render_divider(app, previous, code)

    assert name in text, f"the {code} divider did not use a full name: {text!r}"
    assert code.upper() not in text.split(), (
        f"the {code} divider still shows a bare code: {text!r}"
    )


def test_a_language_name_is_localised_to_the_app_not_the_browser(
    app: AppHarness,
) -> None:
    """A pin: the divider names the language in the app's locale, not the browser's.

    Proven only where the two disagree, which the test asserts before trusting
    the comparison — a browser that happened to match the app locale would pass
    this for the wrong reason.
    """
    _set_ui_locale(app, "pt")
    result = app.page.evaluate(
        """() => ({
            label: languageLabel("de"),
            appName: new Intl.DisplayNames("pt", { type: "language" }).of("de"),
            browserName: new Intl.DisplayNames(undefined, { type: "language" }).of("de"),
        })""",
    )

    assert result["appName"] != result["browserName"], (
        "browser and app locales name German alike; the test cannot tell them apart"
    )
    assert result["label"] == result["appName"], (
        f"the language name followed the browser, not the app: {result}"
    )


def test_the_first_turn_draws_no_divider(app: AppHarness) -> None:
    """Inverse: a divider announces a change, and the first turn changed nothing.

    Showing full names must not come with drawing a "switched to" line above the
    very first message, before anything has been switched.
    """
    _set_ui_locale(app, "en")
    text = app.page.evaluate(
        """(lang) => {
            const chat = document.getElementById("chat");
            chat.innerHTML = "";
            renderedLanguage = "";
            addMessage("assistant", "one", lang);
            const divider = chat.querySelector(".lang-divider");
            return divider ? divider.textContent : "";
        }""",
        "en",
    )
    assert text == "", f"the first turn drew a divider: {text!r}"


def test_an_unchanged_language_draws_no_divider(app: AppHarness) -> None:
    """Inverse: two turns in one language are not a switch.

    Full names must not turn every turn into an announcement; the divider is
    still only for an actual change of language.
    """
    _set_ui_locale(app, "en")
    text = _render_divider(app, "es", "es")
    assert text == "", f"an unchanged language drew a divider: {text!r}"


# --- F14: the interface language can be chosen, persists, stays its own axis ----


def _open_more(app: AppHarness) -> None:
    if not app.page.locator(".sheet.show button.opt[data-id='interface']").is_visible():
        app.page.click("#more")
    app.page.wait_for_selector(".sheet.show", timeout=4000)


def _choose_option(app: AppHarness, option_id: str) -> None:
    app.page.wait_for_selector(
        f".sheet.show button.opt[data-id='{option_id}']",
        timeout=4000,
    )
    app.page.click(f".sheet.show button.opt[data-id='{option_id}']")


def _choose_ui_language(app: AppHarness, locale: str, shot: str | None = None) -> None:
    """Change the interface language through the UI — the control F14 says is absent."""
    _open_more(app)
    _choose_option(app, "interface")
    app.page.wait_for_selector(
        f".sheet.show button.opt[data-id='{locale}']",
        timeout=4000,
    )
    if shot is not None:
        # The control the owner never had: each language named in itself.
        app.screenshot(shot)
    app.page.click(f".sheet.show button.opt[data-id='{locale}']")


def _choose_reply_language(app: AppHarness, code: str) -> None:
    """Change the reply language through its own, existing control."""
    _open_more(app)
    _choose_option(app, "language")
    _choose_option(app, code)


def test_the_ui_language_can_be_changed_and_persists(app: AppHarness) -> None:
    """A pin: the interface language can be changed from the UI and persists.

    Before the fix it was switchable from i18n but from no UI; a switch that did
    not survive a reopen would be one the owner resets every time.
    """
    assert app.page.evaluate("() => window.I18n.locale()") != "es", (
        "the app already opened in Spanish; pick a different target"
    )

    _choose_ui_language(app, "es", shot="app-language-sheet")

    app.page.wait_for_function("() => window.I18n.locale() === 'es'", timeout=4000)
    assert app.page.evaluate("() => document.documentElement.lang") == "es", (
        "the interface language changed but the document did not follow"
    )

    app.reopen()
    assert app.page.evaluate("() => window.I18n.locale()") == "es", (
        "the interface language did not survive a reopen"
    )


def test_the_ui_language_is_independent_of_the_reply_language(app: AppHarness) -> None:
    """A pin, and the inverse: the two language axes must not move each other.

    Someone may want a Portuguese interface and English replies. A control that
    changed both at once would take that choice away.
    """
    _choose_reply_language(app, "pt")
    app.page.wait_for_function(
        "() => window.localStorage.getItem('replyLanguage') === 'pt'",
        timeout=4000,
    )

    _choose_ui_language(app, "es")
    app.page.wait_for_function("() => window.I18n.locale() === 'es'", timeout=4000)

    assert (
        app.page.evaluate("() => window.localStorage.getItem('replyLanguage')") == "pt"
    ), "changing the interface language moved the reply language with it"

    _choose_reply_language(app, "en")
    app.page.wait_for_function(
        "() => window.localStorage.getItem('replyLanguage') === 'en'",
        timeout=4000,
    )
    assert app.page.evaluate("() => window.I18n.locale()") == "es", (
        "changing the reply language moved the interface language with it"
    )


@pytest.mark.parametrize("client", ["v61", "v62"])
def test_an_earlier_choice_returns_once_the_account_is_known(
    app: AppHarness, monkeypatch: pytest.MonkeyPatch, client: str
) -> None:
    if client == "v61":
        monkeypatch.setenv("THERAPY_DOM_CAPTURE_V61", "1")
    app.page.add_init_script("""() => {
      localStorage.setItem("uiLanguage", "es");
      localStorage.setItem("replyLanguage", "pt");
      localStorage.setItem("memoryNoteSeen", "1");
      window.TherapyAccountGate = {accountId: undefined, accountReady: Promise.resolve("one")};
    }""".replace("() => {", "(() => {", 1) + ")()")
    app.reopen()
    app.page.evaluate("""() => {
      TherapyAccountGate.accountId = "one";
      document.dispatchEvent(new Event("therapy:account-changed"));
    }""")
    assert app.page.evaluate("document.getElementById('lang').value") == "pt"
    assert app.page.evaluate("document.getElementById('memory-note').hidden") is True

    app.start_conversation()
    app.await_connection_attempt()
    app.open_channel()
    chosen = [message for message in app.sent() if message["type"] == "reply_language"]
    assert chosen == [{"type": "reply_language", "language": "pt", "app_language": "es"}]
