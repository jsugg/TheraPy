"""The two destructive actions in Your Data, in both client shells."""

from __future__ import annotations

import os
from typing import cast

import pytest
from playwright.sync_api import Request, expect

from tests.suites.dom.harness import ORIGIN, AppHarness
from tests.suites.dom.test_mobile_settings_and_crisis import dom_browser as dom_browser
from tests.suites.dom.test_your_data import (
    _open_data_panel,  # pyright: ignore[reportPrivateUsage]
    _stub_workspace,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

_COPY = {
    "en": ("Delete all data", "Delete account", "Your account stays active."),
    "es": ("Eliminar todos los datos", "Eliminar cuenta", "Tu cuenta seguirá activa."),
    "pt": ("Excluir todos os dados", "Excluir conta", "Sua conta continuará ativa."),
}
_ACCOUNT_RETURN = {
    "en": "You will be signed out and will need a new invite to return.",
    "es": "Se cerrará tu sesión y necesitarás una nueva invitación para volver.",
    "pt": "Sua sessão será encerrada e você precisará de um novo convite para voltar.",
}
# What the person types in the production shell; the server is always sent the English words.
_TYPED = {
    "DELETE EVERYTHING": {"en": "DELETE EVERYTHING", "es": "BORRAR TODO", "pt": "APAGAR TUDO"},
    "DELETE MY ACCOUNT": {"en": "DELETE MY ACCOUNT", "es": "ELIMINAR MI CUENTA", "pt": "EXCLUIR MINHA CONTA"},
}
_WIDTHS = (320, 375, 390, 414, 1280)
_RECORDINGS = """async () => {
    const {openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
    const db = await openRecoveryDatabase('therapy-voice-capture-v62');
    const rows = db.transaction('publications').objectStore('publications').count();
    await new Promise(resolve => { rows.onsuccess = resolve; });
    db.close();
    return rows.result;
}"""
_RECORD = """async () => {
    const {openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
    const db = await openRecoveryDatabase('therapy-voice-capture-v62');
    const tx = db.transaction('publications', 'readwrite');
    tx.objectStore('publications').put({id: 'kept-on-device', pcm: Int16Array.of(1, 2, 3)});
    await new Promise(resolve => { tx.oncomplete = resolve; });
    db.close();
}"""


@pytest.fixture(autouse=True, params=["v61", "v62"])
def client_shell(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.param == "v61":
        monkeypatch.setenv("THERAPY_DOM_CAPTURE_V61", "1")
    else:
        monkeypatch.delenv("THERAPY_DOM_CAPTURE_V61", raising=False)


def _open(app: AppHarness, role: str, *, recently_unlocked: bool = True) -> None:
    _stub_workspace(app)
    if role != "legacy":
        app.api["/api/auth/me"] = {
            "mode": "required",
            "signed_in": True,
            "owner": role == "owner",
            "locked": False,
            "pin_set": True,
            "passkeys": 0,
            "recently_unlocked": recently_unlocked,
        }
        app.api["/api/auth/presence"] = app.api["/api/auth/me"]
        app.page.add_script_tag(url="/ui/account-gate.js")
        app.page.wait_for_function("() => window.TherapyAccountGate?.settled")
    _open_data_panel(app)


@pytest.mark.parametrize("role", ["legacy", "owner", "guest"])
@pytest.mark.parametrize("locale", _COPY)
def test_danger_zone_actions_fit_their_card(
    app: AppHarness, role: str, locale: str
) -> None:
    _open(app, role)
    page = app.page
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    card = page.locator("#delete-card")
    buttons = card.locator("button:visible")
    data_label, account_label, _ = _COPY[locale]
    labels = [data_label, account_label] if role == "guest" else [data_label]
    for width in _WIDTHS:
        page.set_viewport_size({"width": width, "height": 844})
        assert buttons.all_text_contents() == labels, (role, locale, width)
        assert "\u2014" not in card.inner_text(), (role, locale, width)
        defects = cast("list[str]", card.evaluate("""card => {
            const box = card.getBoundingClientRect();
            const buttons = [...card.querySelectorAll('button')].filter(
                button => button.getClientRects().length
            );
            const defects = [];
            for (const button of buttons) {
                const rect = button.getBoundingClientRect();
                const label = document.createRange();
                label.selectNodeContents(button);
                const text = label.getBoundingClientRect();
                if (rect.height < 44) defects.push(button.id + ' tap target under 44 px');
                if (rect.left < box.left || rect.right > box.right ||
                    rect.top < box.top || rect.bottom > box.bottom ||
                    text.left < rect.left || text.right > rect.right) {
                    defects.push(button.id + ' overflows');
                }
            }
            if (buttons.length === 2) {
                const [a, b] = buttons.map(button => button.getBoundingClientRect());
                if (a.left < b.right && b.left < a.right &&
                    a.top < b.bottom && b.top < a.bottom) defects.push('buttons overlap');
            }
            return defects;
        }"""))
        assert not defects, (role, locale, width, defects)


@pytest.mark.parametrize("locale", _COPY)
@pytest.mark.parametrize(
    ("action", "path", "phrase"),
    [
        ("data-delete", "/api/data", "DELETE EVERYTHING"),
        ("account-delete", "/api/auth/account", "DELETE MY ACCOUNT"),
    ],
)
def test_guest_confirms_data_wipe_or_account_removal(
    app: AppHarness, locale: str, action: str, path: str, phrase: str
) -> None:
    _open(app, "guest", recently_unlocked=False)
    page = app.page
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    app.api["/api/auth/unlock/pin"] = {"unlocked": True}
    app.api[path] = {"deleted": True}
    operations: list[str] = []

    def record(request: Request) -> None:
        if request.method == "DELETE":
            operations.append(request.url)

    page.on("request", record)
    page.locator(f"#{action}").click(timeout=4000)
    verify = page.locator("#therapy-confirm")
    expect(verify).to_be_visible()
    assert operations == []
    verify.locator("input").fill("2468")
    verify.locator("input").press("Enter")
    dialog = page.locator(".sheet:visible")
    expect(dialog).to_be_visible()
    assert "\u2014" not in dialog.inner_text()
    subtitle = dialog.locator(".sub").inner_text()
    legacy = bool(os.getenv("THERAPY_DOM_CAPTURE_V61"))
    typed = phrase if legacy else _TYPED[phrase][locale]
    assert typed in subtitle
    if action == "data-delete":
        assert _COPY[locale][2] in subtitle
    else:
        assert _ACCOUNT_RETURN[locale] in subtitle
    field = dialog.locator("[data-sheet-input]")
    field.fill("DELETE")
    if legacy:
        dialog.locator('[data-id="save"]').click()
        expect(dialog).to_be_hidden()
    else:
        # The wrong words leave the sheet open and its action off, instead of closing as if done.
        expect(dialog.locator('[data-id="save"]')).to_have_attribute("aria-disabled", "true")
        dialog.locator('[data-id="save"]').evaluate("el => el.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))")
        page.wait_for_timeout(300)
        expect(dialog).to_be_visible()
        dialog.locator(".opt.ghost").click()
        expect(dialog).to_be_hidden()
    assert operations == []

    app.api["/api/auth/me"]["recently_unlocked"] = True
    page.locator(f"#{action}").click()
    field.fill(typed)
    page.evaluate(_RECORD)
    assert page.evaluate(_RECORDINGS) == 1
    destination = "**/signin.html" if action == "account-delete" else ORIGIN
    with (
        page.expect_navigation(url=destination),
        page.expect_response(f"{ORIGIN.rstrip('/')}{path}") as completed,
    ):
        dialog.locator('[data-id="save"]').click()
    assert completed.value.ok
    assert completed.value.request.post_data_json == {"confirmation": phrase}
    assert operations == [f"{ORIGIN.rstrip('/')}{path}"]
    if action == "data-delete":
        assert page.evaluate(_RECORDINGS) == 0
