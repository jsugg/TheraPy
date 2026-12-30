"""Fingerprint or face on each device: offered, asked for by itself, turned off and on again.

Chromium with a real virtual authenticator against the real server, signed in through the real
sign-in page. A phone and a computer are two browser contexts on one account.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Protocol, cast

import pytest
from playwright.sync_api import Browser, BrowserContext, Page, Route, expect

from tests.utils.served_app import EMAIL, PASSWORD, ServedApp, served_app

pytestmark = pytest.mark.dom

LOCK = "#therapy-lock"
BY_FINGER = "#therapy-lock-passkey"
PIN = "#therapy-lock-pin input"
FIRST_OFFER = "#therapy-lock-offer"
DEVICE_OFFER = "#therapy-device-offer"
ACCEPT = "#therapy-lock-offer-passkey"
LATER = "#therapy-lock-offer-later"
MESSAGE = "#therapy-lock-message"
PIN_FIRST = "#therapy-pin-first"
CONFIRM = "#therapy-confirm"
ROW = 'button.opt[data-id="device-unlock"]'

# What the page asked the system for, and how a tab looks to it.
_WITNESS = """
window.__asks = [];
for (const kind of ["get", "create"]) {
  const real = navigator.credentials?.[kind]?.bind(navigator.credentials);
  if (real) navigator.credentials[kind] = (options) => {
    const own = options.publicKey;
    window.__asks.push({ kind,
      allow: (own.allowCredentials ?? []).map((c) => c.transports ?? null),
      exclude: (own.excludeCredentials ?? []).length,
      attachment: own.authenticatorSelection?.authenticatorAttachment ?? null });
    return real(options);
  };
}
let hidden = false;
let focused = true;
Object.defineProperty(document, "visibilityState", { configurable: true, get: () => hidden ? "hidden" : "visible" });
Object.defineProperty(document, "hidden", { configurable: true, get: () => hidden });
document.hasFocus = () => focused;
window.__away = (value) => { hidden = value; document.dispatchEvent(new Event("visibilitychange")); };
window.__focus = (value) => { focused = value; if (value) window.dispatchEvent(new Event("focus")); };
"""


class _Cdp(Protocol):
    def send(self, method: str, params: dict[str, object] | None = None) -> dict[str, object]: ...


class Device:
    """One installed app: its storage, its page and, unless it has none, its reader."""

    def __init__(
        self, browser: Browser, site: ServedApp, *, reader: bool = True, width: int = 390, locale: str = "en-US",
    ) -> None:
        phone = width < 600
        self.site = site
        self.context: BrowserContext = browser.new_context(
            viewport={"width": width, "height": 800}, locale=locale, has_touch=phone, is_mobile=phone,
            service_workers="block",
        )
        self.context.add_init_script(_WITNESS)
        self.page: Page = self.context.new_page()
        self.errors: list[str] = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.reader: str | None = None
        if reader:
            self.cdp = cast(_Cdp, self.context.new_cdp_session(self.page))
            self.cdp.send("WebAuthn.enable")
            added = self.cdp.send("WebAuthn.addVirtualAuthenticator", {"options": {
                "protocol": "ctap2", "transport": "internal", "hasResidentKey": True,
                "hasUserVerification": True, "isUserVerified": True, "automaticPresenceSimulation": True,
            }})
            self.reader = str(added["authenticatorId"])

    def sign_in(self) -> None:
        self.page.goto(f"{self.site.url}/signin.html?return_to=%2F%3Flaunch%3Dinstalled")
        self.fill_sign_in()

    def fill_sign_in(self) -> None:
        self.page.fill("#email", EMAIL)
        self.page.fill("#password", PASSWORD)
        self.page.press("#password", "Enter")
        self.settled()

    def open(self) -> None:
        """A new window of the installed app: it always starts locked."""
        self.page.goto("about:blank")
        self.page.goto(f"{self.site.url}/?launch=installed")
        self.settled()

    def settled(self) -> None:
        self.page.wait_for_url("**/?launch=installed")
        self.page.wait_for_function("() => window.TherapyAccountGate?.settled === true")

    def set_first_pin(self, pin: str = "2468") -> None:
        self.page.fill(f"{FIRST_OFFER} input[name=pin]", pin)
        self.page.fill(f"{FIRST_OFFER} input[name=again]", pin)
        self.page.click(f"{FIRST_OFFER} button[type=submit]")
        expect(self.page.locator(FIRST_OFFER)).to_have_count(0)

    def enter_pin(self, pin: str = "2468") -> None:
        self.page.fill(PIN, pin)
        self.page.press(PIN, "Enter")
        expect(self.page.locator(f"{LOCK}, [data-gate-leaving]")).to_have_count(0)

    def lock_after_being_away(self) -> None:
        """Leave the app for longer than the limit and come back to it."""
        self.page.evaluate("() => window.__away(true)")
        self.site.clock.ahead += 400
        self.page.wait_for_timeout(200)
        self.page.evaluate("() => window.__away(false)")

    def menu_says(self) -> str:
        """The menu's word for this device, with the menu left open."""
        self.page.click("#more")
        expect(self.page.locator(ROW)).to_be_visible()
        return self.page.locator(f"{ROW} .ov").inner_text()

    def choose(self, choice: str) -> None:
        self.page.click(ROW)
        self.page.click(f'button.opt[data-id="{choice}"]')

    def close_menu(self) -> None:
        self.page.keyboard.press("Escape")
        expect(self.page.locator(ROW)).to_be_hidden()

    def in_the_chat(self) -> None:
        expect(self.page.locator("[data-therapy-gate]")).to_have_count(0)
        expect(self.page.locator("#mic")).to_be_visible()

    def asks(self) -> list[dict[str, object]]:
        return cast("list[dict[str, object]]", self.page.evaluate("() => window.__asks"))

    def accepts(self, verified: bool) -> None:
        """Whether the reader recognises whoever is there from now on."""
        self.cdp.send("WebAuthn.setUserVerified", {"authenticatorId": self.reader, "isUserVerified": verified})

    def answers(self, present: bool) -> None:
        """Whether the system's request is answered at once or stays open."""
        self.cdp.send("WebAuthn.setAutomaticPresenceSimulation", {"authenticatorId": self.reader, "enabled": present})

    def kept_passkeys(self) -> int:
        kept = self.cdp.send("WebAuthn.getCredentials", {"authenticatorId": self.reader})
        return len(cast("list[object]", kept["credentials"]))

    def forget_passkeys(self) -> None:
        self.cdp.send("WebAuthn.clearCredentials", {"authenticatorId": self.reader})


@pytest.fixture
def site(data_dir: Path, monkeypatch: pytest.MonkeyPatch, clean_app_singletons: None) -> Iterator[ServedApp]:
    with served_app(data_dir, monkeypatch) as served:
        yield served


class DeviceFactory(Protocol):
    def __call__(self, *, reader: bool = True, width: int = 390) -> Device: ...


@pytest.fixture
def device(dom_browser: Browser, site: ServedApp) -> Iterator[DeviceFactory]:
    made: list[Device] = []

    def make(*, reader: bool = True, width: int = 390) -> Device:
        made.append(Device(dom_browser, site, reader=reader, width=width))
        return made[-1]

    yield make
    errors = [error for one in made for error in one.errors]
    for one in made:
        one.context.close()
    assert errors == []


@pytest.mark.parametrize("width", [390, 1440])
def test_someone_with_a_pin_is_offered_the_reader_and_next_time_types_nothing(
    device: DeviceFactory, site: ServedApp, width: int,
) -> None:
    phone = device(width=width)
    phone.sign_in()
    phone.set_first_pin()
    phone.open()
    phone.enter_pin()

    expect(phone.page.locator(DEVICE_OFFER)).to_be_visible()
    phone.page.click(ACCEPT)
    phone.in_the_chat()
    assert site.registrations() == 1

    phone.open()
    phone.in_the_chat()
    assert phone.asks() == [
        {"kind": "get", "allow": [["internal"]], "exclude": 0, "attachment": None}
    ]


def test_the_pin_screen_dissolves_into_the_offer(device: DeviceFactory) -> None:
    phone = device()
    phone.sign_in()
    phone.set_first_pin()
    phone.open()
    phone.page.fill(PIN, "2468")
    phone.page.press(PIN, "Enter")
    phone.page.wait_for_function("""(offer) => {
      const sheet = document.querySelector(offer);
      const picture = document.querySelector("[data-gate-leaving]");
      return sheet && picture && sheet.compareDocumentPosition(picture) === Node.DOCUMENT_POSITION_FOLLOWING;
    }""", arg=DEVICE_OFFER, polling=10)
    phone.page.click(ACCEPT)
    phone.in_the_chat()


def test_a_refused_request_says_nothing_until_the_button_is_tapped(device: DeviceFactory) -> None:
    phone = _with_pin_and_reader(device())
    phone.accepts(False)
    phone.open()

    expect(phone.page.locator(BY_FINGER)).to_be_visible()
    phone.page.wait_for_function("() => window.__asks.length === 1")
    phone.page.wait_for_timeout(700)
    expect(phone.page.locator(MESSAGE)).to_be_empty()
    assert len(phone.asks()) == 1, "it asked again by itself"

    phone.page.click(BY_FINGER)
    expect(phone.page.locator(MESSAGE)).to_have_text("That did not work. Try again.")
    phone.enter_pin()
    phone.in_the_chat()

    challenges: list[Route] = []
    phone.page.route("**/api/auth/unlock/passkey/options", lambda route: challenges.append(route))
    phone.open()
    phone.page.click(BY_FINGER)
    phone.page.wait_for_timeout(200)
    assert len(challenges) == 1, "the tap started a second request beside the first"
    challenges[0].continue_()
    expect(phone.page.locator(MESSAGE)).to_have_text("That did not work. Try again.")
    assert len(phone.asks()) == 1


def test_a_second_window_learns_that_this_device_was_set_up(device: DeviceFactory) -> None:
    computer = device(width=1280)
    computer.sign_in()
    second = computer.context.new_page()
    second.goto(computer.site.url)
    second.wait_for_function("() => window.TherapyAccountGate?.settled === true")
    computer.page.click(ACCEPT)
    computer.in_the_chat()
    second.wait_for_function("() => window.TherapyAccountGate.deviceUnlock() === true")

    computer.site.clock.ahead += 400
    second.evaluate("() => fetch('/api/sessions')")
    expect(second.locator(LOCK)).to_be_visible()
    expect(second.locator(BY_FINGER)).to_be_visible()


def test_coming_back_to_the_app_asks_once_more_each_time_it_is_locked(device: DeviceFactory) -> None:
    phone = _with_pin_and_reader(device())
    phone.lock_after_being_away()
    phone.page.wait_for_function("() => window.__asks.some((ask) => ask.kind === 'get')")
    phone.in_the_chat()

    phone.accepts(False)
    phone.lock_after_being_away()
    expect(phone.page.locator(LOCK)).to_be_visible()
    phone.page.wait_for_function("() => window.__asks.filter((ask) => ask.kind === 'get').length === 2")
    phone.accepts(True)
    phone.lock_after_being_away()
    phone.in_the_chat()
    assert [ask["kind"] for ask in phone.asks()] == ["create", "get", "get", "get"]


def test_a_request_left_open_gives_way_to_the_pin_and_is_not_repeated(device: DeviceFactory) -> None:
    phone = _with_pin_and_reader(device())
    phone.answers(False)
    phone.open()
    phone.page.wait_for_function("() => window.__asks.length === 1")
    # The system's own sheet can put the page in the background: coming back from it is no new lock.
    phone.page.evaluate("() => { window.__away(true); window.__away(false); }")
    phone.page.wait_for_timeout(700)
    assert len(phone.asks()) == 1

    phone.enter_pin()
    phone.in_the_chat()
    phone.answers(True)
    phone.page.wait_for_timeout(300)
    phone.in_the_chat()


def test_the_request_waits_for_the_focus_and_for_the_crisis_resources(device: DeviceFactory) -> None:
    phone = _with_pin_and_reader(device())
    phone.page.evaluate("() => document.querySelector('#crisis-resources').showModal()")
    phone.lock_after_being_away()
    expect(phone.page.locator(LOCK)).to_be_visible()
    phone.page.wait_for_timeout(500)
    assert [ask["kind"] for ask in phone.asks()] == ["create"], "it asked over the crisis resources"

    phone.page.evaluate("() => { window.__focus(false); document.querySelector('#crisis-resources').close(); }")
    phone.page.wait_for_timeout(300)
    assert [ask["kind"] for ask in phone.asks()] == ["create"], "it asked a page without focus"
    phone.page.evaluate("() => window.__focus(true)")
    phone.in_the_chat()


def test_an_answer_older_than_the_unlock_does_not_lock_the_app_again(device: DeviceFactory) -> None:
    """On some phones the system's sheet hides the page, which then asks the server as the face is accepted."""
    phone = _with_pin_and_reader(device())
    challenges: list[Route] = []
    phone.page.route("**/api/auth/unlock/passkey/options", lambda route: challenges.append(route))
    phone.open()
    expect(phone.page.locator(LOCK)).to_be_visible()
    held: list[Route] = []
    phone.page.route("**/api/auth/presence", lambda route: held.append(route) if '"visible":true' in
                     (route.request.post_data or "") else route.continue_())
    phone.page.evaluate("() => { window.__away(true); window.__away(false); }")
    phone.page.wait_for_timeout(300)
    assert len(held) == 1
    late = held[0].fetch()
    assert late.json()["locked"] is True
    assert len(challenges) == 1
    challenges[0].continue_()
    phone.in_the_chat()
    held[0].fulfill(response=late)
    phone.page.wait_for_timeout(500)
    phone.in_the_chat()


def test_a_phone_and_a_computer_of_one_account_are_independent(device: DeviceFactory, site: ServedApp) -> None:
    phone = device()
    phone.sign_in()
    phone.page.click(ACCEPT)
    phone.in_the_chat()
    assert (site.has_pin(), site.registrations()) == (False, 1)

    computer = device(width=1280)
    computer.sign_in()
    offer = computer.page.locator(DEVICE_OFFER)
    expect(offer).to_contain_text("Choose how to unlock on this device")
    computer.page.click(ACCEPT)
    computer.in_the_chat()
    assert site.registrations() == 2
    assert [ask["exclude"] for ask in computer.asks()] == [0]
    computer.open()
    computer.in_the_chat()

    assert computer.menu_says() == "On"
    computer.choose("off")
    computer.page.fill(f"{PIN_FIRST} input[name=pin]", "2468")
    computer.page.fill(f"{PIN_FIRST} input[name=again]", "2468")
    computer.page.click(f"{PIN_FIRST} button[type=submit]")
    computer.in_the_chat()
    computer.page.wait_for_function("() => window.TherapyAccountGate.deviceUnlock() === false")
    assert (site.has_pin(), site.registrations()) == (True, 1)
    computer.open()
    expect(computer.page.locator(PIN)).to_be_visible()
    expect(computer.page.locator(BY_FINGER)).to_have_count(0)
    computer.enter_pin()
    computer.in_the_chat()
    assert computer.menu_says() == "Off"

    phone.open()
    phone.in_the_chat()
    assert phone.menu_says() == "On"


def test_a_computer_without_a_reader_gets_a_pin_and_no_button_that_cannot_work(
    device: DeviceFactory, site: ServedApp,
) -> None:
    phone = device()
    phone.sign_in()
    phone.page.click(ACCEPT)
    phone.in_the_chat()

    computer = device(reader=False, width=1440)
    computer.sign_in()
    expect(computer.page.locator(DEVICE_OFFER)).to_contain_text("Set a PIN to unlock here")
    expect(computer.page.locator(ACCEPT)).to_have_count(0)
    computer.page.click(LATER)
    computer.in_the_chat()
    computer.page.click("#more")
    expect(computer.page.locator('button.opt[data-id="debug"]')).to_be_visible()
    expect(computer.page.locator(ROW)).to_have_count(0)
    computer.close_menu()

    computer.open()
    expect(computer.page.locator(LOCK)).to_contain_text("Nothing is set up on this device to unlock it.")
    expect(computer.page.locator(BY_FINGER)).to_have_count(0)
    computer.page.click("#therapy-lock-signin")
    computer.page.wait_for_url("**/signin.html?**")
    computer.fill_sign_in()
    computer.in_the_chat()

    computer.page.evaluate("() => localStorage.removeItem('therapy.lock.offer.later.here')")
    computer.open()
    computer.page.click("#therapy-lock-signin")
    computer.page.wait_for_url("**/signin.html?**")
    computer.fill_sign_in()
    computer.page.fill(f"{DEVICE_OFFER} input[name=pin]", "2468")
    computer.page.fill(f"{DEVICE_OFFER} input[name=again]", "2468")
    computer.page.click(f"{DEVICE_OFFER} button[type=submit]")
    computer.in_the_chat()
    computer.open()
    computer.enter_pin()
    computer.in_the_chat()
    assert computer.asks() == []

    phone.open()
    phone.in_the_chat()


@pytest.mark.parametrize("person", ["said not now", "turned it off", "only has a PIN"])
def test_anyone_can_change_their_mind_in_the_menu(device: DeviceFactory, site: ServedApp, person: str) -> None:
    phone = device()
    phone.sign_in()
    phone.set_first_pin()
    if person != "only has a PIN":
        phone.open()
        phone.enter_pin()
        phone.page.click(LATER if person == "said not now" else ACCEPT)
        phone.in_the_chat()
    if person == "said not now":
        phone.open()
        phone.enter_pin()
        phone.in_the_chat()
    if person == "turned it off":
        assert phone.menu_says() == "On"
        phone.choose("off")
        expect(phone.page.locator(f"{ROW} .ov")).to_have_text("Off")
        phone.close_menu()
        assert (site.registrations(), phone.kept_passkeys()) == (0, 0)
        phone.open()
        expect(phone.page.locator(BY_FINGER)).to_have_count(0)
        phone.enter_pin()
        phone.in_the_chat()
        assert phone.asks() == []

    assert phone.menu_says() == "Off"
    phone.choose("on")
    expect(phone.page.locator(f"{ROW} .ov")).to_have_text("On")
    phone.close_menu()
    assert site.registrations() == 1
    phone.open()
    phone.in_the_chat()

    assert phone.menu_says() == "On"
    phone.choose("off")
    expect(phone.page.locator(f"{ROW} .ov")).to_have_text("Off")
    assert site.registrations() == 0


def test_the_only_lock_is_not_turned_off_before_there_is_a_pin(device: DeviceFactory, site: ServedApp) -> None:
    phone = device(width=320)
    phone.sign_in()
    phone.page.click(ACCEPT)
    phone.in_the_chat()
    assert phone.menu_says() == "On"
    phone.choose("off")

    sheet = phone.page.locator(PIN_FIRST)
    expect(sheet).to_be_visible()
    phone.page.click("#therapy-pin-first-cancel")
    phone.in_the_chat()
    assert (site.has_pin(), site.registrations()) == (False, 1)
    assert phone.menu_says() == "On"
    phone.choose("off")
    phone.page.fill(f"{PIN_FIRST} input[name=pin]", "2468")
    phone.page.fill(f"{PIN_FIRST} input[name=again]", "2468")
    phone.page.click(f"{PIN_FIRST} button[type=submit]")
    phone.in_the_chat()
    phone.page.wait_for_function("() => window.TherapyAccountGate.deviceUnlock() === false")
    assert (site.has_pin(), site.registrations()) == (True, 0)


def test_long_after_the_unlock_the_menu_asks_who_it_is_first(device: DeviceFactory, site: ServedApp) -> None:
    phone = device()
    phone.sign_in()
    phone.set_first_pin()
    for _ in range(3):
        site.clock.ahead += 250
        phone.page.evaluate("""() => fetch("/api/auth/presence", { method: "POST",
          headers: { "content-type": "application/json" }, body: '{"visible":true,"active":true}' })""")
    assert phone.menu_says() == "Off"
    phone.choose("on")

    expect(phone.page.locator(CONFIRM)).to_be_visible()
    expect(phone.page.locator(ROW)).to_have_count(0)
    assert site.registrations() == 0
    phone.page.fill(f"{CONFIRM} input", "2468")
    phone.page.press(f"{CONFIRM} input", "Enter")
    phone.in_the_chat()
    phone.page.wait_for_function("() => window.TherapyAccountGate.deviceUnlock() === true")
    assert site.registrations() == 1


def test_a_cancelled_registration_turns_nothing_on(device: DeviceFactory, site: ServedApp) -> None:
    phone = device()
    phone.sign_in()
    phone.set_first_pin()
    phone.accepts(False)
    assert phone.menu_says() == "Off"
    phone.choose("on")
    expect(phone.page.locator(".toast.show")).to_contain_text("That did not work. Try again.")
    expect(phone.page.locator(f"{ROW} .ov")).to_have_text("Off")
    phone.close_menu()
    phone.open()
    expect(phone.page.locator(BY_FINGER)).to_have_count(0)
    phone.enter_pin()

    phone.page.click(ACCEPT)
    expect(phone.page.locator(MESSAGE)).to_have_text("That did not work. Try again.")
    phone.accepts(True)
    phone.page.dblclick(ACCEPT)
    phone.in_the_chat()
    assert (site.registrations(), phone.kept_passkeys()) == (1, 1)


@pytest.mark.parametrize("gone", ["from the phone's settings", "from the page's storage"])
def test_a_registration_that_is_gone_ends_in_a_sign_in_and_a_new_one(
    device: DeviceFactory, site: ServedApp, gone: str,
) -> None:
    phone = device()
    phone.sign_in()
    phone.page.click(ACCEPT)
    phone.in_the_chat()
    if gone == "from the phone's settings":
        phone.forget_passkeys()
        phone.open()
        phone.page.wait_for_function("() => window.__asks.length === 1")
        phone.page.wait_for_timeout(500)
        expect(phone.page.locator(MESSAGE)).to_be_empty()
        phone.page.click(f"{LOCK} a")
    else:
        phone.page.evaluate("() => localStorage.clear()")
        phone.open()
        expect(phone.page.locator(BY_FINGER)).to_have_count(0)
        phone.page.click("#therapy-lock-signin")
    phone.page.wait_for_url("**/signin.html?**")
    phone.fill_sign_in()
    if gone == "from the phone's settings":
        phone.in_the_chat()
        assert phone.menu_says() == "On"
        phone.choose("off")
        phone.page.fill(f"{PIN_FIRST} input[name=pin]", "2468")
        phone.page.fill(f"{PIN_FIRST} input[name=again]", "2468")
        phone.page.click(f"{PIN_FIRST} button[type=submit]")
        phone.page.wait_for_function("() => window.TherapyAccountGate.deviceUnlock() === false")
        assert phone.menu_says() == "Off"
        phone.choose("on")
        expect(phone.page.locator(f"{ROW} .ov")).to_have_text("On")
        phone.close_menu()
    else:
        phone.page.click(ACCEPT)
        phone.in_the_chat()
    phone.open()
    phone.in_the_chat()


def test_a_computer_needs_no_mouse(device: DeviceFactory, site: ServedApp) -> None:
    computer = device(width=1280)
    keyboard, page = computer.page.keyboard, computer.page
    computer.sign_in()
    computer.set_first_pin()
    computer.open()
    expect(page.locator(PIN)).to_be_focused()
    _ringed(page)
    keyboard.type("2468")
    keyboard.press("Enter")
    expect(page.locator(ACCEPT)).to_be_focused()
    _ringed(page)
    for stop in (LATER, f"{DEVICE_OFFER} #therapy-lock-crisis"):
        keyboard.press("Tab")
        expect(page.locator(stop)).to_be_focused()
        _ringed(page)
    keyboard.press("Escape")
    computer.in_the_chat()
    computer.open()
    keyboard.type("2468")
    keyboard.press("Enter")
    computer.in_the_chat()

    page.focus("#more")
    keyboard.press("Enter")
    for _ in range(30):
        if page.evaluate("() => document.activeElement?.dataset.id") == "device-unlock":
            break
        keyboard.press("Tab")
    _ringed(page)
    keyboard.press("Enter")
    expect(page.locator('button.opt[data-id="on"]')).to_be_visible()
    # The answers are one stop for Tab; the arrow keys walk them.
    for _ in range(30):
        if page.evaluate("() => document.activeElement?.getAttribute('role')") == "radio":
            break
        keyboard.press("Tab")
    for _ in range(4):
        if page.evaluate("() => document.activeElement?.dataset.id") == "on":
            break
        keyboard.press("ArrowDown")
    assert page.evaluate("() => document.activeElement?.dataset.id") == "on"
    _ringed(page)
    keyboard.press("Enter")
    expect(page.locator(f"{ROW} .ov")).to_have_text("On")
    expect(page.locator(ROW)).to_be_focused()
    computer.close_menu()
    assert site.registrations() == 1
    computer.open()
    computer.in_the_chat()


def _ringed(page: Page) -> None:
    ring = page.evaluate("""() => {
      const style = getComputedStyle(document.activeElement);
      return { width: parseFloat(style.outlineWidth), style: style.outlineStyle, shadow: style.boxShadow };
    }""")
    assert (ring["style"] != "none" and ring["width"] >= 1) or ring["shadow"] != "none", ring


def _with_pin_and_reader(phone: Device) -> Device:
    phone.sign_in()
    phone.set_first_pin()
    phone.open()
    phone.enter_pin()
    phone.page.click(ACCEPT)
    phone.in_the_chat()
    return phone


def test_tapping_passkey_while_auto_prompt_is_initializing_joins_without_error_or_400(
    device: DeviceFactory,
) -> None:
    """Android Chrome race: tapping Unlock while askByItself's credentials.get is pending must not
    start a second request (which throws OperationError -> 'That did not work.' and overwrites
    the server challenge -> 400 passkey_rejected when the native sheet resolves)."""
    phone = _with_pin_and_reader(device())
    page = phone.page

    # Simulate Android Credential Manager: first credentials.get() stays pending until released,
    # ignores signal.abort() while initializing, and rejects any concurrent second get() with
    # OperationError ("A request is already pending"), exactly as Chrome on Android does.
    page.add_init_script(
        """
        (() => {
          if (!navigator.credentials?.get) return;
          const origGet = navigator.credentials.get.bind(navigator.credentials);
          let pending = false;
          let releaseFirst = null;
          window.__firstGetReady = false;
          window.__releaseFirstGet = () => releaseFirst?.();
          navigator.credentials.get = (options) => {
            if (pending) {
              return Promise.reject(new DOMException("A request is already pending.", "OperationError"));
            }
            pending = true;
            window.__firstGetReady = true;
            return new Promise((resolve, reject) => {
              releaseFirst = () => {
                // Call the real virtual authenticator without the aborted signal (as Android does
                // when its native biometric sheet finishes initializing after an abort).
                origGet({ publicKey: options.publicKey }).then(
                  (cred) => { pending = false; resolve(cred); },
                  (err) => { pending = false; reject(err); },
                );
              };
            });
          };
        })();
        """
    )

    options_calls = 0
    unlock_statuses: list[int] = []

    def track_options(route: Route) -> None:
        nonlocal options_calls
        options_calls += 1
        route.continue_()

    page.route("**/api/auth/unlock/passkey/options", track_options)
    page.on(
        "response",
        lambda resp: unlock_statuses.append(resp.status)
        if resp.url.endswith("/api/auth/unlock/passkey")
        else None,
    )

    phone.open()
    expect(page.locator(BY_FINGER)).to_be_visible()
    page.wait_for_function("() => window.__firstGetReady === true", timeout=5_000)

    # User taps "Unlock with fingerprint or face" while askByItself's prompt is still initializing.
    page.click(BY_FINGER)
    page.wait_for_timeout(300)

    # Must NOT show "That did not work. Try again." and must NOT overwrite the server challenge.
    expect(page.locator(MESSAGE)).to_be_empty()
    assert options_calls == 1, f"expected 1 challenge request, got {options_calls}"

    # Native biometric sheet pops up and user authenticates -> must unlock with 200 (never 400).
    page.evaluate("() => window.__releaseFirstGet()")
    phone.in_the_chat()
    assert unlock_statuses == [200], unlock_statuses


def test_tapping_passkey_again_clears_previous_error_immediately(
    device: DeviceFactory,
) -> None:
    """After a failed tapped passkey attempt, tapping Unlock again clears the error before prompting."""
    phone = _with_pin_and_reader(device())
    page = phone.page
    phone.accepts(False)
    phone.open()
    page.wait_for_function("() => window.__asks.length === 1")
    page.wait_for_timeout(400)

    page.click(BY_FINGER)
    expect(page.locator(MESSAGE)).to_have_text("That did not work. Try again.")

    # Hold the next /options call so we can observe the message right after tapping.
    held: list[Route] = []
    page.route("**/api/auth/unlock/passkey/options", lambda route: held.append(route))
    phone.accepts(True)
    page.click(BY_FINGER)
    expect(page.locator(MESSAGE)).to_be_empty()
    assert len(held) == 1
    held[0].continue_()
    phone.in_the_chat()
