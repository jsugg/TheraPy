"""An iPhone or iPad outside the Home Screen is told how to get push.

Apple exposes Web Push only to a web app added to the Home Screen from Safari.
In a Safari tab, or Chrome, Firefox or Edge on iOS, `PushManager` and
`Notification` are absent, and the panel used to say only that this browser
cannot receive push: true, and useless, because the remedy is three taps away.

The hint is for that case alone. An app already on the Home Screen without push
is an iOS before 16.4 and adding it again changes nothing, so it keeps the
generic sentence, as does every non-iOS browser without the Push API.

Chrome on iOS puts Share in its address bar rather than behind Safari's ⋯,
so a Chrome tab gets its own steps; Safari and every other iOS browser keep
the Safari steps.

Both shells are covered: the v62 client and the v61 fallback old tabs still run.
"""

from __future__ import annotations

from typing import Any, cast

import pytest

from tests.suites.dom.harness import AppHarness, wait_for_client
from tests.suites.dom.test_check_ins import open_check_ins, stub_check_ins

pytestmark = pytest.mark.dom

IPHONE_SAFARI = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1"
)
IPHONE_CHROME = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) CriOS/131.0.6778.73 Mobile/15E148 Safari/604.1"
)
IPAD_CHROME = (
    "Mozilla/5.0 (iPad; CPU OS 18_1 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) CriOS/131.0.6778.73 Mobile/15E148 Safari/604.1"
)
# Chrome on iPad with Request Desktop Site: a Mac UA that still carries CriOS.
IPAD_CHROME_DESKTOP_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) CriOS/131 Version/11.1.1 Safari/605.1.15"
)
IPHONE_FIREFOX = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) FxiOS/133.0 Mobile/15E148 Safari/605.1.15"
)
IPAD_DESKTOP_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/18.1 Safari/605.1.15"
)
ANDROID_FIREFOX = "Mozilla/5.0 (Android 14; Mobile; rv:133.0) Gecko/133.0 Firefox/133.0"

HINT = {
    "en": {
        "pill": "Install first",
        "button": "Add to Home Screen",
        "caption": (
            "To turn on notifications on iPhone or iPad, open TheraPy in Safari, "
            "tap Share (under ⋯ if hidden) → Add to Home Screen (under View More "
            "if needed), then open it from your Home Screen."
        ),
    },
    "es": {
        "pill": "Instala primero",
        "button": "Añadir a pantalla de inicio",
        "caption": (
            "Para activar las notificaciones en iPhone o iPad, abre TheraPy en Safari, "
            "toca Compartir (en ⋯ si está oculto) → Añadir a pantalla de inicio "
            "(en Ver más si hace falta) y luego ábrelo desde tu pantalla de inicio."
        ),
    },
    "pt": {
        "pill": "Instale primeiro",
        "button": "Adicionar à Tela de Início",
        "caption": (
            "Para ativar as notificações no iPhone ou iPad, abra o TheraPy no Safari, "
            "toque em Compartilhar (em ⋯ se estiver oculto) → Adicionar à Tela de Início "
            "(em Ver mais se precisar) e depois abra-o pela Tela de Início."
        ),
    },
}
CHROME_CAPTION = {
    "en": (
        "To turn on notifications on iPhone or iPad, tap Share in Chrome's address "
        "bar → Add to Home Screen (or open TheraPy in Safari to add it), then open "
        "it from your Home Screen."
    ),
    "es": (
        "Para activar las notificaciones en iPhone o iPad, toca Compartir en la barra "
        "de direcciones de Chrome → Añadir a pantalla de inicio (o abre TheraPy en "
        "Safari para añadirlo) y luego ábrelo desde tu pantalla de inicio."
    ),
    "pt": (
        "Para ativar as notificações no iPhone ou iPad, toque em Compartilhar na barra "
        "de endereços do Chrome → Adicionar à Tela de Início (ou abra o TheraPy no "
        "Safari para adicioná-lo) e depois abra-o pela Tela de Início."
    ),
}
UNSUPPORTED_CAPTION = (
    "This browser can't receive encrypted push, so check-ins wait until you open "
    "the app. Everything else works as usual."
)
WIDTHS = [320, 375, 414, 1280]


@pytest.fixture(params=["v62", "v61"])
def shell(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    name = cast("str", request.param)
    if name == "v61":
        monkeypatch.setenv("THERAPY_DOM_CAPTURE_V61", "1")
    else:
        monkeypatch.delenv("THERAPY_DOM_CAPTURE_V61", raising=False)
    return name


@pytest.fixture
def device(shell: str, request: pytest.FixtureRequest) -> AppHarness:
    return cast("AppHarness", request.getfixturevalue("app"))


def _become(
    app: AppHarness,
    *,
    user_agent: str,
    platform: str = "iPhone",
    touch_points: int = 5,
    push_api: bool = False,
    home_screen: str = "",
) -> None:
    """Reload as the given device, so the client sees it from its first script.

    `home_screen` is "navigator" (iOS's own flag), "display-mode" (the media
    query) or "" for a browser tab.
    """
    app.page.add_init_script(
        f"""(() => {{
            const define = (target, key, value) =>
                Object.defineProperty(target, key, {{ configurable: true, get: () => value }});
            define(navigator, "userAgent", {user_agent!r});
            define(navigator, "platform", {platform!r});
            define(navigator, "maxTouchPoints", {touch_points});
            if ({str(home_screen == "navigator").lower()}) define(navigator, "standalone", true);
            if ({str(home_screen == "display-mode").lower()}) {{
                const real = window.matchMedia.bind(window);
                window.matchMedia = (query) => {{
                    const list = real(query);
                    if (/display-mode:\\s*standalone/.test(query)) define(list, "matches", true);
                    return list;
                }};
            }}
            if (!{str(push_api).lower()}) {{
                delete window.PushManager;
                delete window.Notification;
            }} else {{
                navigator.serviceWorker.getRegistration = async () => ({{
                    active: {{ state: "activated" }},
                    pushManager: {{ getSubscription: async () => null }},
                }});
            }}
        }})();"""
    )
    app.page.reload()
    wait_for_client(app.page)
    stub_check_ins(app)


_READ_PANEL = """() => {
    const panel = document.getElementById("push-panel");
    const text = (id) => (document.getElementById(id).textContent || "").trim();
    const shown = (id) => {
        const el = document.getElementById(id);
        return !el.hidden && getComputedStyle(el).display !== "none" && el.getClientRects().length > 0;
    };
    return {
        state: panel.dataset.state,
        pill: text("push-state"),
        button: text("push-subscribe"),
        buttonShown: shown("push-subscribe"),
        disabled: document.getElementById("push-subscribe").disabled,
        caption: text("push-consequence"),
        unsubscribeShown: shown("push-unsubscribe"),
        recheckShown: shown("push-recheck"),
    };
}"""

# Every visible piece of the panel inside its own container, with nothing
# clipped inside itself, and the panel inside its card.
_PANEL_OVERFLOWS = """() => {
    const panel = document.getElementById("push-panel");
    const pairs = [
        [panel, panel.closest(".workspace-card")],
        [panel.querySelector(".push-head"), panel],
        [panel.querySelector(".push-head h4"), panel.querySelector(".push-head")],
        [document.getElementById("push-state"), panel.querySelector(".push-head")],
        [document.getElementById("push-consequence"), panel],
        [panel.querySelector(".push-actions"), panel],
        [document.getElementById("push-subscribe"), panel.querySelector(".push-actions")],
    ];
    const problems = [];
    for (const [el, box] of pairs) {
        if (!el || el.getClientRects().length === 0 || getComputedStyle(el).display === "none") continue;
        const r = el.getBoundingClientRect();
        const b = box.getBoundingClientRect();
        const name = el.id || el.className || el.tagName;
        if (r.left < b.left - 0.5 || r.right > b.right + 0.5) {
            problems.push(`${name} [${r.left.toFixed(1)}, ${r.right.toFixed(1)}] outside [${b.left.toFixed(1)}, ${b.right.toFixed(1)}]`);
        }
        if (el.scrollWidth > el.clientWidth + 1) problems.push(`${name} clips: ${el.scrollWidth} > ${el.clientWidth}`);
    }
    if (document.documentElement.scrollWidth > window.innerWidth) {
        problems.push(`page scrolls sideways: ${document.documentElement.scrollWidth} > ${window.innerWidth}`);
    }
    return problems;
}"""

_READ_MENU_ROW = """() => {
    const row = document.querySelector(".sheet.show button.opt[data-id='notifications']");
    if (!row) return null;
    const value = row.querySelector(".ov");
    const r = row.getBoundingClientRect();
    const problems = [];
    for (const el of row.querySelectorAll(".ot, .ov, .od")) {
        const e = el.getBoundingClientRect();
        if (e.left < r.left - 0.5 || e.right > r.right + 0.5) {
            problems.push(`${el.className} [${e.left.toFixed(1)}, ${e.right.toFixed(1)}] outside row [${r.left.toFixed(1)}, ${r.right.toFixed(1)}]`);
        }
        if (el.scrollWidth > el.clientWidth + 1) problems.push(`${el.className} clips: ${el.scrollWidth} > ${el.clientWidth}`);
    }
    const sheet = row.closest(".sheet").getBoundingClientRect();
    if (r.left < sheet.left - 0.5 || r.right > sheet.right + 0.5) problems.push("row outside its sheet");
    if (r.right > window.innerWidth || r.left < 0) problems.push("row outside the viewport");
    return {
        value: value ? value.textContent.trim() : null,
        badge: value ? value.dataset.badge || null : null,
        problems,
    };
}"""


def _panel(app: AppHarness) -> dict[str, Any]:
    return cast("dict[str, Any]", app.page.evaluate(_READ_PANEL))


def _assert_hint(app: AppHarness, locale: str, *, chrome: bool = False) -> None:
    panel = _panel(app)
    expected = {
        **HINT[locale],
        **({"caption": CHROME_CAPTION[locale]} if chrome else {}),
    }
    assert panel["state"] == "home-screen", (
        f"the iOS tab does not read as home-screen: {panel}"
    )
    assert panel["pill"] == expected["pill"], panel
    assert panel["button"] == expected["button"], panel
    assert panel["buttonShown"], f"the Add to Home Screen label is not shown: {panel}"
    assert panel["disabled"], f"the Add to Home Screen label is pressable: {panel}"
    assert panel["caption"] == expected["caption"], panel
    assert not panel["unsubscribeShown"], panel
    assert not panel["recheckShown"], panel


def _assert_layout_at_every_width(app: AppHarness, label: str) -> None:
    for width in WIDTHS:
        app.page.set_viewport_size({"width": width, "height": 844})
        app.page.evaluate("() => new Promise(requestAnimationFrame)")
        problems = app.page.evaluate(_PANEL_OVERFLOWS)
        assert problems == [], f"{label} at {width}px: {problems}"
    app.page.set_viewport_size({"width": 390, "height": 844})


def _open_menu(app: AppHarness) -> dict[str, Any]:
    app.page.click("#more")
    app.page.wait_for_selector(
        ".sheet.show button.opt[data-id='notifications']", timeout=4000
    )
    return cast("dict[str, Any]", app.page.evaluate(_READ_MENU_ROW))


def _close_menu(app: AppHarness) -> None:
    app.page.keyboard.press("Escape")
    app.page.wait_for_selector(".sheet.show", state="detached", timeout=4000)


@pytest.mark.parametrize(
    ("user_agent", "platform", "chrome"),
    [
        (IPHONE_SAFARI, "iPhone", False),
        (IPAD_DESKTOP_UA, "MacIntel", False),
        (IPHONE_FIREFOX, "iPhone", False),
        (IPHONE_CHROME, "iPhone", True),
        (IPAD_CHROME, "iPad", True),
        (IPAD_CHROME_DESKTOP_UA, "MacIntel", True),
    ],
    ids=[
        "iphone-safari",
        "ipados-desktop-ua",
        "iphone-firefox",
        "iphone-chrome",
        "ipad-chrome",
        "ipad-chrome-desktop-ua",
    ],
)
def test_an_ios_browser_tab_explains_the_home_screen_steps(
    device: AppHarness, shell: str, user_agent: str, platform: str, chrome: bool
) -> None:
    _become(device, user_agent=user_agent, platform=platform)
    open_check_ins(device)

    for locale in ["en", "es", "pt", "en"]:
        device.page.evaluate("(l) => window.I18n.setLocale(l)", locale)
        _assert_hint(device, locale, chrome=chrome)
        _assert_layout_at_every_width(device, f"{shell} {locale} panel")


def test_the_menu_row_names_the_state_and_opens_the_steps(
    device: AppHarness, shell: str
) -> None:
    if shell == "v61":
        pytest.skip("the v61 menu has no notifications row")
    _become(device, user_agent=IPHONE_SAFARI)

    for locale in ["en", "es", "pt"]:
        device.page.evaluate("(l) => window.I18n.setLocale(l)", locale)
        for width in WIDTHS:
            device.page.set_viewport_size({"width": width, "height": 844})
            row = _open_menu(device)
            assert row is not None
            assert row["value"] == HINT[locale]["pill"], row
            assert row["badge"] in {"muted", "accent"}, row
            assert row["problems"] == [], (
                f"{locale} menu row at {width}px: {row['problems']}"
            )
            _close_menu(device)
    device.page.evaluate("() => window.I18n.setLocale('en')")
    device.page.set_viewport_size({"width": 320, "height": 844})

    _open_menu(device)
    device.page.click(".sheet.show button.opt[data-id='notifications']")
    device.page.wait_for_selector("#push-panel", state="visible", timeout=4000)
    device.page.wait_for_selector(
        "#model-nodes:not([aria-busy])", state="attached", timeout=6000
    )
    _assert_hint(device, "en")
    in_view = device.page.evaluate(
        """() => {
            const r = document.getElementById("push-consequence").getBoundingClientRect();
            return r.top >= 0 && r.top < window.innerHeight;
        }"""
    )
    assert in_view, "the row opened the panel but the steps are not on screen"


@pytest.mark.parametrize(
    "user_agent", [IPHONE_SAFARI, IPHONE_CHROME], ids=["safari", "crios"]
)
@pytest.mark.parametrize("home_screen", ["navigator", "display-mode"])
def test_an_ios_home_screen_app_with_push_offers_turn_on(
    device: AppHarness, home_screen: str, user_agent: str
) -> None:
    _become(device, user_agent=user_agent, push_api=True, home_screen=home_screen)
    open_check_ins(device)

    panel = _panel(device)
    assert panel["state"] == "off", panel
    assert panel["button"] == "Turn on push notifications", panel
    assert not panel["disabled"], panel


@pytest.mark.parametrize(
    "user_agent", [IPHONE_SAFARI, IPHONE_CHROME], ids=["safari", "crios"]
)
@pytest.mark.parametrize("home_screen", ["navigator", "display-mode"])
def test_an_ios_home_screen_app_without_push_is_not_told_to_add_it_again(
    device: AppHarness, home_screen: str, user_agent: str
) -> None:
    _become(device, user_agent=user_agent, home_screen=home_screen)
    open_check_ins(device)

    panel = _panel(device)
    assert panel["state"] == "unsupported", panel
    assert panel["caption"] == UNSUPPORTED_CAPTION, panel
    assert panel["button"] != HINT["en"]["button"], panel


def test_a_browser_elsewhere_without_push_keeps_the_generic_sentence(
    device: AppHarness, shell: str
) -> None:
    _become(device, user_agent=ANDROID_FIREFOX, platform="Linux armv8l")
    if shell == "v62":
        row = _open_menu(device)
        assert row is not None
        assert row["value"] == "Unavailable", row
        assert row["badge"] == "muted", row
        _close_menu(device)
    open_check_ins(device)

    panel = _panel(device)
    assert panel["caption"] == UNSUPPORTED_CAPTION, panel
    assert panel["button"] == "Encrypted push isn't available in this browser", panel
    _assert_layout_at_every_width(device, f"{shell} unsupported panel")


def test_a_desktop_mac_without_touch_is_not_taken_for_an_ipad(
    device: AppHarness,
) -> None:
    _become(device, user_agent=IPAD_DESKTOP_UA, platform="MacIntel", touch_points=0)
    open_check_ins(device)

    assert _panel(device)["caption"] == UNSUPPORTED_CAPTION


def test_refused_notifications_on_an_iphone_still_read_as_blocked(
    device: AppHarness,
) -> None:
    _become(device, user_agent=IPHONE_SAFARI, push_api=True, home_screen="navigator")
    device.page.evaluate(
        """() => Object.defineProperty(Notification, "permission", {
            configurable: true, get: () => "denied",
        })"""
    )
    open_check_ins(device)

    panel = _panel(device)
    assert panel["button"] == "Blocked in this browser", panel
    assert panel["caption"].startswith("Notifications are blocked for this site"), panel
