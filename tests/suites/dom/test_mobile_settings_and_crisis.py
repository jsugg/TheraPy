from collections.abc import Generator
from pathlib import Path

import pytest
from playwright.sync_api import Browser, expect, sync_playwright

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_check_ins import (
    _channel,  # pyright: ignore[reportPrivateUsage]
    open_check_ins,
    stub_check_ins,
)
from tests.suites.dom.test_crisis_prompt_recovery import open_crisis_from_menu
from tests.utils import current_chrome
from therapy.server import app as server

pytestmark = pytest.mark.dom
PHONE_WIDTHS = [320, 375, 390, 414]


@pytest.fixture(scope="module", params=["chromium", "webkit"])
def dom_browser(request: pytest.FixtureRequest) -> Generator[Browser]:
    with sync_playwright() as play:
        if request.param == "chromium":
            browser = play.chromium.launch(
                executable_path=current_chrome.launch_options().get("executable_path"),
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


@pytest.mark.parametrize("width", [*PHONE_WIDTHS, 768, 1280])
@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_channel_fields_fit_their_grid_cells(app: AppHarness, width: int, locale: str) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 844})
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    stub_check_ins(app, channels=[
        _channel(channel="digest", enabled=True, frequency="daily", quiet_end="08:00"),
        _channel(channel="greeting", enabled=True, frequency="weekly", quiet_end="08:00"),
    ])
    open_check_ins(app)
    forms = page.locator(".channel-settings")
    expect(forms).to_have_count(2)
    times = forms.locator('input[type="time"]')
    assert times.evaluate_all("inputs => inputs.map(input => input.value)") == [
        "22:00", "08:00", "18:00", "22:00", "08:00", "18:00",
    ]

    for stress_mode in ("normal", "intrinsic_desktop", "ios_overlay_200px"):
        if stress_mode == "intrinsic_desktop":
            times.evaluate_all("""inputs => inputs.forEach(input => {
                input.style.width = 'max-content';
                input.style.fontSize = '32px';
            })""")
        elif stress_mode == "ios_overlay_200px":
            # Real iOS 26 Safari enforces an unshrinkable ~196px box on native
            # <input type="time"> even with appearance: none; min-width: 0; max-width: 100%.
            # Verify that the iOS overlay keeps the label track, painted ::after box,
            # and card completely contained with zero overlap between sibling fields.
            page.evaluate("document.documentElement.setAttribute('data-ios-time-overlay', '')")
            times.evaluate_all("""inputs => inputs.forEach(input => {
                input.style.width = '';
                input.style.fontSize = '';
                input.style.setProperty('min-width', '200px', 'important');
            })""")
        defects = forms.evaluate_all("""(forms, { stress }) => {
            const rect = element => element.getBoundingClientRect();
            const inside = (inner, outer) => inner.left >= outer.left - 0.5 && inner.right <= outer.right + 0.5
                && inner.top >= outer.top - 0.5 && inner.bottom <= outer.bottom + 0.5;
            const overlaps = (a, b) => a.left < b.right - 0.5 && a.right > b.left + 0.5
                && a.top < b.bottom - 0.5 && a.bottom > b.top + 0.5;
            const defects = [];
            for (const form of forms) {
                const channel = form.querySelector('h4').textContent;
                const card = rect(form.closest('.workspace-card'));
                const fields = [...form.querySelectorAll('label:has(> input, > select)')];
                const controls = fields.map(label => label.querySelector('input, select'));
                if (fields.length !== 6) defects.push([channel, 'field count', fields.length]);
                fields.forEach((label, i) => {
                    const control = controls[i];
                    const lRect = rect(label);
                    if (!inside(lRect, rect(form)) || !inside(lRect, card)) {
                        defects.push([channel, label.firstElementChild.textContent, 'LABEL',
                            'outside form or card', lRect.left, lRect.right, card.right]);
                    }
                    if (stress === 'ios_overlay_200px' && control.type === 'time') {
                        const lStyle = getComputedStyle(label);
                        const cStyle = getComputedStyle(control);
                        const after = getComputedStyle(label, '::after');
                        if (lStyle.overflowX !== 'hidden') {
                            defects.push([channel, control.value, 'ios time-field missing overflow hidden']);
                        }
                        if (cStyle.position !== 'absolute') {
                            defects.push([channel, control.value, 'ios time input still in grid flow']);
                        }
                        if (parseFloat(after.minHeight) < 44 || !after.content.includes(control.value)) {
                            defects.push([channel, control.value, 'ios ::after display mismatch', after.content, after.minHeight]);
                        }
                        if (form.scrollWidth > form.clientWidth + 1) {
                            defects.push([channel, control.value, 'form horizontal overflow in ios overlay', form.scrollWidth, form.clientWidth]);
                        }
                    } else {
                        for (const element of [label, ...label.children]) {
                            const bounds = rect(element);
                            if (!inside(bounds, lRect) || !inside(bounds, rect(form)) || !inside(bounds, card)) {
                                defects.push([channel, label.firstElementChild.textContent, element.tagName,
                                    'outside field, form or card', bounds.left, bounds.right, card.right]);
                            }
                        }
                        if (control.type === 'time' && rect(control).height < 44) {
                            defects.push([channel, control.value, 'tap height', rect(control).height]);
                        }
                        if (stress === 'normal' && control.type === 'time' && control.scrollWidth > control.clientWidth) {
                            defects.push([channel, control.value, 'time editor clips']);
                        }
                    }
                });
                // Zero overlap between ANY two labels (and controls outside ios overlay).
                for (let i = 0; i < fields.length; i++) {
                    for (let j = i + 1; j < fields.length; j++) {
                        if (overlaps(rect(fields[i]), rect(fields[j]))) {
                            defects.push([channel, 'labels overlap', i, j]);
                        }
                        if (stress !== 'ios_overlay_200px' && overlaps(rect(controls[i]), rect(controls[j]))) {
                            defects.push([channel, 'controls overlap', i, j,
                                rect(controls[i]).right, rect(controls[j]).left]);
                        }
                    }
                }
                for (const [left, right] of [[1, 2], [3, 4]]) {
                    const a = rect(fields[left]), b = rect(fields[right]);
                    if (a.right > b.left + 0.5 || a.top >= b.bottom || b.top >= a.bottom) {
                        defects.push([channel, 'fields must share a row without overlap', left, right,
                            a.right, b.left]);
                    }
                }
            }
            return defects;
        }""", {"stress": stress_mode})
        assert not defects, f"{width}px {locale}, stress={stress_mode}: {defects}"

    # Verify live data-time sync when user changes a time value via native picker.
    first_time = times.first
    first_time.fill("07:15")
    assert first_time.evaluate("el => el.closest('label').dataset.time") == "07:15"
    page.evaluate("document.documentElement.removeAttribute('data-ios-time-overlay')")

    assert times.evaluate_all("""inputs => inputs.every(input => {
        const style = getComputedStyle(input);
        return style.appearance === 'none' && style.colorScheme === 'dark';
    })""")


CRISIS_COPY = {
    "en": (
        "Crisis resources", "CVV crisis support",
        "SAMU emergency ambulance (free, 24/7 where SAMU operates)",
        "Emergency numbers differ by community. Call your local emergency number.",
    ),
    "es": (
        "Ayuda en crisis", "CVV, apoyo en situaciones de crisis",
        "Ambulancia de urgencias del SAMU (gratuita, las 24 horas donde opera el servicio)",
        "Los números de emergencia varían según la comunidad. Llama al número de emergencias local.",
    ),
    "pt": (
        "Ajuda em crise", "CVV, apoio em situações de crise",
        "Ambulância de emergência do SAMU (gratuita, 24 horas por dia onde o serviço opera)",
        "Os números de emergência variam de acordo com a comunidade. Ligue para o número de emergência local.",
    ),
}


@pytest.mark.parametrize("width", [*PHONE_WIDTHS, 1280])
@pytest.mark.parametrize("location", ["BR", "CA-NU"])
def test_open_crisis_dialog_follows_the_ui_language(
    app: AppHarness, width: int, location: str,
) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 844})
    page.evaluate("I18n.setLocale('pt')")
    app.api["/api/crisis-resources"] = server._crisis_resources_payload(  # pyright: ignore[reportPrivateUsage]
        location, None,
    )
    open_crisis_from_menu(page)
    dialog = page.locator("#crisis-resources")
    numbers = ["188", "192"] if location == "BR" else ["988"]
    first_number = dialog.get_by_role("link", name=numbers[0], exact=True)
    expect(first_number).to_be_visible()
    first_number.focus()

    for locale in ("pt", "es", "en", "pt"):
        page.evaluate("locale => I18n.setLocale(locale)", locale)
        heading, cvv, samu, guidance = CRISIS_COPY[locale]
        expect(dialog).to_have_accessible_name(heading)
        if location == "BR":
            expect(dialog.locator("#crisis-contacts li")).to_have_text([
                f"{cvv} · 188", f"{samu} · 192",
            ], timeout=2000)
        else:
            expect(dialog.locator("#crisis-regional-emergency")).to_have_text(
                guidance, timeout=2000,
            )
            expect(dialog.locator("#crisis-local-emergency")).to_be_hidden()
        expect(first_number).to_be_focused()
        assert dialog.locator("a[href^='tel:']").evaluate_all(
            "links => links.map(link => link.getAttribute('href'))",
        ) == [f"tel:{number}" for number in numbers]
        assert dialog.evaluate("""dialog => {
            const selectors = 'h2, button, #crisis-contacts, li, label, select, #crisis-fallback, a';
            const outer = dialog.getBoundingClientRect();
            return dialog.scrollWidth <= dialog.clientWidth
                && outer.left >= 0 && outer.right <= innerWidth
                && outer.top >= 0 && outer.bottom <= innerHeight
                && [...dialog.querySelectorAll(selectors)].filter(item => item.getClientRects().length)
                    .every(item => {
                        const bounds = item.getBoundingClientRect();
                        return bounds.left >= outer.left && bounds.right <= outer.right
                            && bounds.top >= outer.top && bounds.bottom <= outer.bottom;
                    });
        }"""), f"Crisis content overflows at {width}px in {locale} for {location}"
