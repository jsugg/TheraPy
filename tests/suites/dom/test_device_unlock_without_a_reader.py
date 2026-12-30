"""Firefox and WebKit on a computer without a fingerprint or face reader, against the real server.

Neither has a virtual authenticator in Playwright: the PIN, the way in without one and a refused
automatic request are what these engines can show here.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from playwright.sync_api import Browser, Page, expect, sync_playwright

from tests.utils.served_app import EMAIL, PASSWORD, ServedApp, served_app

pytestmark = pytest.mark.dom

_REFUSING = """
window.PublicKeyCredential ||= class {};
if (!navigator.credentials) Object.defineProperty(navigator, "credentials", { value: {} });
navigator.credentials.get = () => {
  window.__asked = (window.__asked ?? 0) + 1;
  return Promise.reject(new DOMException("refused", "NotAllowedError"));
};
"""


@pytest.fixture(scope="module", params=["firefox", "webkit"])
def engine(request: pytest.FixtureRequest) -> Iterator[Browser]:
    with sync_playwright() as play:
        kind = play.firefox if request.param == "firefox" else play.webkit
        if not Path(kind.executable_path).is_file():
            pytest.skip(f"{request.param} is not installed")
        browser = kind.launch()
        yield browser
        browser.close()


@pytest.fixture
def site(
    engine: Browser, data_dir: Path, tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch, clean_app_singletons: None,
) -> Iterator[ServedApp]:
    # WebKit keeps no Secure cookie from http://localhost.
    tls = tmp_path_factory.mktemp("tls") if engine.browser_type.name == "webkit" else None
    with served_app(data_dir, monkeypatch, tls=tls) as served:
        yield served


@pytest.fixture(params=[1280, 1440])
def computer(engine: Browser, request: pytest.FixtureRequest) -> Iterator[Page]:
    context = engine.new_context(
        viewport={"width": request.param, "height": 800}, locale="en-US", ignore_https_errors=True,
        service_workers="block",
    )
    yield context.new_page()
    context.close()


def _open(page: Page, site: ServedApp) -> None:
    page.goto("about:blank")
    page.goto(f"{site.url}/?launch=installed", wait_until="domcontentloaded")
    page.wait_for_function("() => window.TherapyAccountGate?.settled === true")


def _sign_in(page: Page) -> None:
    page.fill("#email", EMAIL)
    page.fill("#password", PASSWORD)
    page.press("#password", "Enter")
    page.wait_for_url("**/?launch=installed")
    page.wait_for_function("() => window.TherapyAccountGate?.settled === true")


def _set_pin(page: Page, sheet: str) -> None:
    expect(page.locator(f"{sheet} input[name=pin]")).to_be_focused()
    page.keyboard.type("2468")
    page.keyboard.press("Tab")
    page.keyboard.type("2468")
    page.keyboard.press("Enter")
    _in_the_chat(page)


def _type_the_pin(page: Page) -> None:
    expect(page.locator("#therapy-lock-pin input")).to_be_focused()
    page.keyboard.type("2468")
    page.keyboard.press("Enter")
    _in_the_chat(page)


def _in_the_chat(page: Page) -> None:
    expect(page.locator("[data-therapy-gate]")).to_have_count(0)
    expect(page.locator("#mic")).to_be_visible()


def test_the_pin_opens_it_and_nothing_offers_a_reader(computer: Page, site: ServedApp) -> None:
    computer.goto(f"{site.url}/signin.html?return_to=%2F%3Flaunch%3Dinstalled")
    _sign_in(computer)
    expect(computer.locator("#therapy-lock-offer")).to_be_visible()
    expect(computer.locator("#therapy-lock-offer-passkey")).to_have_count(0)
    _set_pin(computer, "#therapy-lock-offer")

    _open(computer, site)
    assert computer.locator("input[type=password]").count() == 0
    expect(computer.locator("#therapy-lock-passkey")).to_have_count(0)
    _type_the_pin(computer)
    computer.click("#more")
    expect(computer.locator('button.opt[data-id="debug"]')).to_be_visible()
    expect(computer.locator('button.opt[data-id="device-unlock"]')).to_have_count(0)


def test_an_account_locked_by_the_phone_ends_with_a_pin_of_its_own(computer: Page, site: ServedApp) -> None:
    phone = site.catalog.resolve_session(site.catalog.issue_session(site.account_id, method="test"))
    assert phone is not None
    site.catalog.add_passkey(phone.session_id, b"the phone's own", b"key", -7, 0)
    computer.goto(f"{site.url}/signin.html?return_to=%2F%3Flaunch%3Dinstalled")
    _sign_in(computer)
    expect(computer.locator("#therapy-device-offer")).to_contain_text("Set a PIN to unlock here")
    computer.keyboard.press("Escape")
    _in_the_chat(computer)

    _open(computer, site)
    expect(computer.locator("#therapy-lock")).to_contain_text("Nothing is set up on this device to unlock it.")
    expect(computer.locator("#therapy-lock-signin")).to_be_focused()
    computer.evaluate("() => localStorage.clear()")
    computer.keyboard.press("Enter")
    computer.wait_for_url("**/signin.html?**")
    _sign_in(computer)
    _set_pin(computer, "#therapy-device-offer")
    _open(computer, site)
    _type_the_pin(computer)
    assert site.registrations() == 1


def test_a_refused_automatic_request_leaves_no_error(computer: Page, site: ServedApp) -> None:
    phone = site.catalog.resolve_session(site.catalog.issue_session(site.account_id, method="test"))
    assert phone is not None
    site.catalog.set_pin(phone.session_id, "2468")
    site.catalog.add_passkey(phone.session_id, b"its own", b"key", -7, 0)
    computer.add_init_script(_REFUSING)
    computer.goto(f"{site.url}/signin.html?return_to=%2F%3Flaunch%3Dinstalled")
    computer.evaluate("(id) => localStorage.setItem('therapy.lock.device.' + id, 'aXRzIG93bg')", site.account_id)
    _sign_in(computer)
    _open(computer, site)

    computer.wait_for_function("() => window.__asked === 1")
    computer.wait_for_timeout(500)
    expect(computer.locator("#therapy-lock-message")).to_be_empty()
    expect(computer.locator("#therapy-lock-passkey")).to_be_focused()
    assert computer.evaluate("() => window.__asked") == 1
    computer.keyboard.press("Enter")
    expect(computer.locator("#therapy-lock-message")).to_have_text("That did not work. Try again.")
    computer.keyboard.press("Tab")
    _type_the_pin(computer)
