"""The app lock on the page: the lock screen, the offer to set one up, and when it asks.

The server decides whether a sign-in is locked; the page shows the lock screen
over the app (a running call goes on beneath it) and reports when it goes to
the background and comes back, so the server can lock after the limit.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, cast

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import ORIGIN, registered_here
from therapy.accounts.unlock import (
    b64url,
    b64url_decode,
    verify_assertion,
    verify_registration,
)

pytestmark = pytest.mark.dom

_GATE = (
    '<!doctype html><meta charset="utf-8"><title>app</title><main id="app"><button id="talk">Talk</button>'
    '</main><script src="/ui/account-gate.js"></script>'
)
_RP_ID = "localhost"
_PAGE_ORIGIN = "http://localhost"

_VISIBILITY = """
(() => {
  let hidden = false;
  Object.defineProperty(document, "visibilityState", {
    configurable: true, get: () => (hidden ? "hidden" : "visible"),
  });
  Object.defineProperty(document, "hidden", { configurable: true, get: () => hidden });
  window.__setHidden = (value) => {
    hidden = value;
    document.dispatchEvent(new Event("visibilitychange"));
  };
})();
"""


@dataclass
class FakeServer:
    locked: bool = False
    pin_set: bool = False
    passkeys: int = 0
    recently_unlocked: bool = True
    pin_answers: list[tuple[int, dict[str, object]]] = field(
        default_factory=list[tuple[int, dict[str, object]]]
    )
    presence: list[bool] = field(default_factory=list[bool])
    reports: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    locks: int = 0
    unreachable: bool = False
    offline: bool = False
    pins_set: list[str] = field(default_factory=list[str])
    challenge: str = ""
    credential: tuple[bytes, bytes, int] | None = None
    refused_changes: list[str] = field(default_factory=list[str])
    personal_device: bool | None = None
    completed_turns: int | None = None

    def me(self) -> dict[str, object]:
        body: dict[str, object] = {
            "mode": "required",
            "signed_in": True,
            "locked": self.locked,
            "pin_set": self.pin_set,
            "passkeys": self.passkeys,
            "recently_unlocked": self.recently_unlocked,
            "lock_after_seconds": 300,
        }
        if self.personal_device is not None:
            body["personal_device"] = self.personal_device
        if self.completed_turns is not None:
            body["completed_turns"] = self.completed_turns
        return body

    def handle(self, route: Route) -> None:
        request = route.request
        if self.offline:
            route.abort()
            return
        path = request.url.split("localhost", 1)[1].split("?", 1)[0]
        body = json.loads(request.post_data or "null")
        status, answer = self._answer(request.method, path, body)
        route.fulfill(
            status=status, content_type="application/json", body=json.dumps(answer)
        )

    def _answer(
        self, method: str, path: str, body: dict[str, object] | None
    ) -> tuple[int, object]:
        if self.unreachable:
            return 503, {}
        if path == "/api/auth/me":
            return 200, self.me()
        if path == "/api/auth/presence":
            assert body is not None
            self.presence.append(bool(body["visible"]))
            self.reports.append(body)
            return 200, self.me()
        if path == "/api/auth/lock" and method == "POST":
            self.locks += 1
            self.locked = True
            return 200, {"locked": True}
        if path == "/api/auth/unlock/pin":
            status, answer = self.pin_answers.pop(0)
            if status == 200:
                self.locked = False
                self.recently_unlocked = True
            return status, answer
        changes = ("/api/auth/pin", "/api/auth/passkeys/options", "/api/auth/passkeys")
        if path in changes and not self.recently_unlocked:
            self.refused_changes.append(path)
            return 403, {"detail": "unlock_required"}
        if path == "/api/auth/pin" and method == "PUT":
            assert body is not None
            self.pins_set.append(str(body["pin"]))
            self.pin_set = True
            return 200, {"pin_set": True}
        if path == "/api/auth/passkeys/options":
            self.challenge = b64url(b"register-challenge-0123456789abc")
            return 200, {
                "challenge": self.challenge,
                "rp_id": _RP_ID,
                "user_id": b64url(b"acct_test"),
                "algorithms": [-7, -257],
                "exclude": [],
            }
        if path == "/api/auth/passkeys":
            assert body is not None
            credential_id = b64url_decode(str(body["credential_id"]))
            public_key = b64url_decode(str(body["public_key"]))
            algorithm = int(str(body["algorithm"]))
            count = verify_registration(
                client_data_json=b64url_decode(str(body["client_data_json"])),
                authenticator_data=b64url_decode(str(body["authenticator_data"])),
                credential_id=credential_id,
                public_key=public_key,
                algorithm=algorithm,
                challenge=self.challenge,
                origin=_PAGE_ORIGIN,
                rp_id=_RP_ID,
            )
            self.credential = (credential_id, public_key, algorithm)
            self.passkeys = 1
            assert count >= 0
            return 201, {"passkeys": 1}
        if path == "/api/auth/unlock/passkey/options":
            if self.credential is None:
                return 409, {"detail": "no_passkey"}
            self.challenge = b64url(b"unlock-challenge-0123456789abcdef")
            return 200, {
                "challenge": self.challenge,
                "rp_id": _RP_ID,
                "allow": [b64url(self.credential[0])],
            }
        if path == "/api/auth/unlock/passkey":
            assert body is not None
            assert self.credential is not None
            assert b64url_decode(str(body["credential_id"])) == self.credential[0]
            verify_assertion(
                client_data_json=b64url_decode(str(body["client_data_json"])),
                authenticator_data=b64url_decode(str(body["authenticator_data"])),
                signature=b64url_decode(str(body["signature"])),
                public_key=self.credential[1],
                algorithm=self.credential[2],
                challenge=self.challenge,
                origin=_PAGE_ORIGIN,
                rp_id=_RP_ID,
                stored_sign_count=0,
            )
            self.locked = False
            return 200, {"unlocked": True}
        return 404, {"detail": "Not Found"}


def _open(page: Page, server: FakeServer, body: str = _GATE, *, installed: bool = False) -> None:
    url = f"{ORIGIN}?launch=installed" if installed else ORIGIN
    page.add_init_script(_VISIBILITY)
    page.route("**/api/auth/**", server.handle)
    page.route(
        url,
        lambda route: route.fulfill(status=200, content_type="text/html", body=body),
    )
    page.goto(url)
    page.wait_for_function("() => window.TherapyAccountGate?.settled === true")


def _until(page: Page, condition: Callable[[], bool]) -> None:
    """Let the page's requests reach the routed server until ``condition`` holds."""
    for _ in range(100):
        if condition():
            return
        page.wait_for_timeout(20)
    raise AssertionError("the page never made the expected request")


class _Cdp(Protocol):
    def send(self, method: str, params: dict[str, object] | None = None) -> object: ...


def _virtual_platform_authenticator(page: Page) -> None:
    cdp = cast(_Cdp, page.context.new_cdp_session(page))
    cdp.send("WebAuthn.enable")
    cdp.send(
        "WebAuthn.addVirtualAuthenticator",
        {
            "options": {
                "protocol": "ctap2",
                "transport": "internal",
                "hasResidentKey": True,
                "hasUserVerification": True,
                "isUserVerified": True,
                "automaticPresenceSimulation": True,
            }
        },
    )


def test_a_locked_app_opens_only_with_the_right_pin(static_page: Page) -> None:
    server = FakeServer(locked=True, pin_set=True)
    server.pin_answers = [(403, {"detail": "wrong_pin"}), (200, {"unlocked": True})]

    _open(static_page, server)

    lock = static_page.locator("#therapy-lock")
    expect(lock).to_be_visible()
    expect(static_page.locator("#therapy-lock-passkey")).to_have_count(0)
    assert static_page.evaluate("() => document.getElementById('app').inert") is True
    static_page.fill("#therapy-lock-pin input", "1111")
    static_page.press("#therapy-lock-pin input", "Enter")
    expect(static_page.locator("#therapy-lock-message")).to_contain_text("Wrong PIN")

    static_page.fill("#therapy-lock-pin input", "2468")
    static_page.press("#therapy-lock-pin input", "Enter")

    expect(lock).to_have_count(0)
    assert static_page.evaluate("() => document.getElementById('app').inert") is False


def test_too_many_wrong_pins_say_how_long_to_wait(static_page: Page) -> None:
    server = FakeServer(locked=True, pin_set=True)
    server.pin_answers = [(429, {"detail": "wait", "retry_after": 900})]
    _open(static_page, server)

    static_page.fill("#therapy-lock-pin input", "1111")
    static_page.press("#therapy-lock-pin input", "Enter")

    expect(static_page.locator("#therapy-lock-message")).to_contain_text("15 minutes")


def test_a_pin_that_ends_the_sign_in_leads_to_sign_in(static_page: Page) -> None:
    server = FakeServer(locked=True, pin_set=True)
    server.pin_answers = [(401, {"detail": "signed_out"})]
    _open(static_page, server)

    static_page.fill("#therapy-lock-pin input", "1111")
    static_page.press("#therapy-lock-pin input", "Enter")

    static_page.wait_for_url("**/signin.html?**")


def test_the_offer_sets_a_pin_typed_twice_the_same(static_page: Page) -> None:
    server = FakeServer()
    _open(static_page, server)
    expect(static_page.locator("#therapy-lock-offer")).to_be_visible()

    static_page.fill("#therapy-lock-offer-pin input[name=pin]", "2468")
    static_page.fill("#therapy-lock-offer-pin input[name=again]", "2469")
    static_page.click("#therapy-lock-offer-pin button")
    expect(static_page.locator("#therapy-lock-message")).to_contain_text("not the same")
    assert server.pins_set == []

    static_page.fill("#therapy-lock-offer-pin input[name=again]", "2468")
    static_page.click("#therapy-lock-offer-pin button")

    expect(static_page.locator("#therapy-lock-offer")).to_have_count(0)
    assert server.pins_set == ["2468"]


def test_not_now_hides_the_offer_and_it_stays_hidden(static_page: Page) -> None:
    _open(static_page, FakeServer())

    static_page.click("#therapy-lock-offer-later")
    expect(static_page.locator("#therapy-lock-offer")).to_have_count(0)
    static_page.reload()
    static_page.wait_for_function("() => window.TherapyAccountGate?.settled === true")

    expect(static_page.locator("#therapy-lock-offer")).to_have_count(0)


def test_fingerprint_or_face_set_up_from_the_offer_then_unlocks(
    static_page: Page,
) -> None:
    _virtual_platform_authenticator(static_page)
    server = FakeServer()
    _open(static_page, server)

    static_page.click("#therapy-lock-offer-passkey")
    expect(static_page.locator("#therapy-lock-offer")).to_have_count(0)
    assert server.passkeys == 1

    server.locked = True
    static_page.evaluate("() => window.__setHidden(true)")
    static_page.evaluate("() => window.__setHidden(false)")

    _until(static_page, lambda: not server.locked)
    expect(static_page.locator("#therapy-lock")).to_have_count(0)
    expect(static_page.locator("#talk")).to_be_visible()


def test_a_pin_set_long_after_the_sign_in_asks_for_a_fresh_sign_in_first(
    static_page: Page,
) -> None:
    server = FakeServer(recently_unlocked=False)
    _open(static_page, server)

    static_page.fill("#therapy-lock-offer-pin input[name=pin]", "2468")
    static_page.fill("#therapy-lock-offer-pin input[name=again]", "2468")
    static_page.click("#therapy-lock-offer-pin button")

    confirm = static_page.locator("#therapy-confirm")
    expect(confirm).to_be_visible()
    expect(confirm.locator("a[href^='/signin.html?return_to=']")).to_have_count(1)
    assert server.refused_changes == ["/api/auth/pin"]
    assert server.pins_set == []


def test_a_passkey_added_long_after_the_sign_in_asks_for_a_fresh_sign_in_first(
    static_page: Page,
) -> None:
    _virtual_platform_authenticator(static_page)
    server = FakeServer(recently_unlocked=False)
    _open(static_page, server)

    static_page.click("#therapy-lock-offer-passkey")

    confirm = static_page.locator("#therapy-confirm")
    expect(confirm).to_be_visible()
    expect(confirm.locator("a[href^='/signin.html?return_to=']")).to_have_count(1)
    assert server.refused_changes == ["/api/auth/passkeys/options"]
    assert server.passkeys == 0


def test_the_page_reports_going_away_and_coming_back(static_page: Page) -> None:
    server = FakeServer(pin_set=True)
    _open(static_page, server)

    static_page.evaluate("() => window.__setHidden(true)")
    static_page.evaluate("() => window.__setHidden(false)")

    _until(static_page, lambda: len(server.presence) >= 2)
    assert server.presence[:2] == [False, True]


def test_an_open_page_keeps_its_unlock_alive(static_page: Page) -> None:
    server = FakeServer(pin_set=True)
    static_page.clock.install()
    _open(static_page, server)

    static_page.clock.run_for(61_000)

    _until(static_page, lambda: True in server.presence)


def test_without_a_lock_the_page_reports_nothing(static_page: Page) -> None:
    server = FakeServer()
    _open(static_page, server)
    static_page.click("#therapy-lock-offer-later")

    static_page.evaluate("() => window.__setHidden(true)")
    static_page.evaluate("() => window.__setHidden(false)")
    static_page.wait_for_timeout(200)

    assert server.presence == []


def test_an_installed_launch_locks_this_tab_and_the_others(static_page: Page) -> None:
    server = FakeServer(pin_set=True)
    other = static_page.context.new_page()
    _open(other, server)
    expect(other.locator("#talk")).to_be_visible()

    _open(static_page, server, installed=True)

    expect(static_page.locator("#therapy-lock")).to_be_visible()
    expect(static_page.locator("#talk")).to_be_hidden()
    expect(other.locator("#therapy-lock")).to_be_visible()
    expect(other.locator("#talk")).to_be_hidden()
    assert server.locks == 1


def test_covering_and_uncovering_tell_the_app(static_page: Page) -> None:
    server = FakeServer(pin_set=True)
    server.pin_answers = [(200, {"unlocked": True})]
    static_page.add_init_script(
        """
        window.__cover = [];
        document.addEventListener("therapy:covered", () => window.__cover.push("covered"));
        document.addEventListener("therapy:uncovered", () => window.__cover.push("uncovered"));
        """
    )
    _open(static_page, server)
    expect(static_page.locator("#talk")).to_be_visible()
    assert static_page.evaluate("() => window.__cover") == ["covered", "uncovered"]

    _open(static_page.context.new_page(), server, installed=True)
    expect(static_page.locator("#therapy-lock")).to_be_visible()
    assert static_page.evaluate("() => window.__cover") == [
        "covered",
        "uncovered",
        "covered",
    ]

    static_page.fill("#therapy-lock-pin input", "2468")
    static_page.press("#therapy-lock-pin input", "Enter")
    expect(static_page.locator("#therapy-lock")).to_have_count(0)
    assert static_page.evaluate("() => window.__cover") == [
        "covered",
        "uncovered",
        "covered",
        "uncovered",
    ]


def test_the_app_stays_covered_until_the_server_says_it_is_unlocked(
    static_page: Page,
) -> None:
    server = FakeServer(pin_set=True)
    held: list[Route] = []
    static_page.route("**/api/auth/me", lambda route: held.append(route))
    static_page.route(
        f"{ORIGIN}",
        lambda route: route.fulfill(status=200, content_type="text/html", body=_GATE),
    )
    static_page.goto(ORIGIN)
    _until(static_page, lambda: bool(held))

    expect(static_page.locator("#talk")).to_be_hidden()

    held[0].fulfill(
        status=200, content_type="application/json", body=json.dumps(server.me())
    )
    expect(static_page.locator("#talk")).to_be_visible()


@pytest.mark.parametrize("failure", ["error", "offline"])
def test_a_failed_check_never_shows_the_app(static_page: Page, failure: str) -> None:
    server = FakeServer(
        pin_set=True, unreachable=failure == "error", offline=failure == "offline"
    )
    _open(static_page, server)

    expect(static_page.locator("#therapy-unreachable")).to_be_visible()
    expect(static_page.locator("#talk")).to_be_hidden()

    server.unreachable = server.offline = False
    static_page.click("#therapy-retry")

    expect(static_page.locator("#talk")).to_be_visible()
    expect(static_page.locator("#therapy-unreachable")).to_have_count(0)


def test_coming_back_covers_the_app_until_the_server_confirms(
    static_page: Page,
) -> None:
    server = FakeServer(pin_set=True)
    _open(static_page, server)
    expect(static_page.locator("#talk")).to_be_visible()

    static_page.evaluate("() => window.__setHidden(true)")
    expect(static_page.locator("#talk")).to_be_hidden()
    server.unreachable = True
    static_page.evaluate("() => window.__setHidden(false)")

    expect(static_page.locator("#therapy-unreachable")).to_be_visible()
    expect(static_page.locator("#talk")).to_be_hidden()
    server.unreachable = False
    static_page.click("#therapy-retry")
    expect(static_page.locator("#talk")).to_be_visible()


def test_only_a_tap_or_a_key_counts_as_use_and_each_tab_says_which_it_is(
    static_page: Page,
) -> None:
    server = FakeServer(pin_set=True)
    static_page.clock.install()
    _open(static_page, server)

    static_page.clock.run_for(61_000)
    _until(static_page, lambda: len(server.reports) >= 1)
    heartbeat = server.reports[0]
    assert heartbeat["visible"] is True
    assert heartbeat["active"] is False
    tab = heartbeat["tab"]
    assert isinstance(tab, str)
    assert len(tab) >= 16

    static_page.click("#talk")
    _until(static_page, lambda: len(server.reports) >= 2)
    assert server.reports[1]["visible"] is True
    assert server.reports[1]["tab"] == tab
    assert server.reports[1]["active"] is True
    hb_seq = heartbeat["seq"]
    click_seq = server.reports[1]["seq"]
    assert isinstance(hb_seq, int)
    assert isinstance(click_seq, int)
    assert click_seq > hb_seq

    other = static_page.context.new_page()
    _open(other, server)
    other.evaluate("() => window.__setHidden(true)")
    _until(static_page, lambda: len(server.reports) >= 3)
    assert server.reports[2]["tab"] not in ("", tab)


# The app's own data buttons, as `app.js` wires them: a click does the work.
_DATA_PAGE = (
    '<!doctype html><title>app</title><main id="app">'
    '<button id="data-export">Export</button><button id="data-delete">Delete</button>'
    "</main><script>window.__clicked = [];"
    'for (const id of ["data-export", "data-delete"]) document.getElementById(id)'
    ".addEventListener('click', () => window.__clicked.push(id));"
    "window.__load = () => fetch('/api/sessions');"
    '</script><script src="/ui/account-gate.js"></script>'
)


def _clicked(page: Page) -> list[str]:
    return page.evaluate("() => window.__clicked")


def test_my_data_after_a_recent_unlock_goes_straight_through(
    static_page: Page,
) -> None:
    _open(static_page, FakeServer(pin_set=True), _DATA_PAGE)

    static_page.click("#data-export")

    _until(static_page, lambda: _clicked(static_page) == ["data-export"])
    expect(static_page.locator("#therapy-confirm")).to_have_count(0)


def test_my_data_without_a_recent_unlock_asks_for_the_pin_first(
    static_page: Page,
) -> None:
    server = FakeServer(pin_set=True, recently_unlocked=False)
    server.pin_answers = [(200, {"unlocked": True})]
    _open(static_page, server, _DATA_PAGE)

    static_page.click("#data-delete")

    confirm = static_page.locator("#therapy-confirm")
    expect(confirm).to_be_visible()
    assert _clicked(static_page) == []
    static_page.fill("#therapy-confirm input", "2468")
    static_page.press("#therapy-confirm input", "Enter")
    expect(confirm).to_have_count(0)
    _until(static_page, lambda: _clicked(static_page) == ["data-delete"])


def test_my_data_without_a_lock_asks_for_a_fresh_sign_in(static_page: Page) -> None:
    _open(static_page, FakeServer(recently_unlocked=False), _DATA_PAGE)
    static_page.click("#therapy-lock-offer-later")

    static_page.click("#data-export")

    confirm = static_page.locator("#therapy-confirm")
    expect(confirm).to_be_visible()
    expect(confirm.locator("input")).to_have_count(0)
    expect(confirm.locator("a[href^='/signin.html?return_to=']")).to_have_count(1)
    static_page.click("#therapy-confirm-cancel")
    expect(confirm).to_have_count(0)
    assert _clicked(static_page) == []


def test_a_signed_out_answer_to_the_app_leads_to_sign_in(static_page: Page) -> None:
    static_page.route(
        "**/api/sessions",
        lambda route: route.fulfill(
            status=401, content_type="application/json", body='{"detail":"signed_out"}'
        ),
    )
    _open(static_page, FakeServer(pin_set=True), _DATA_PAGE)

    static_page.evaluate("() => window.__load()")

    static_page.wait_for_url("**/signin.html?**")


@pytest.mark.parametrize("width", [320, 360, 414, 1280])
def test_lock_screen_places_crisis_button_at_bottom_and_focuses_unlock(
    static_page: Page, width: int,
) -> None:
    """Lock screen centers Unlock as primary/focused action and anchors crisis control at bottom."""
    static_page.set_viewport_size({"width": width, "height": 780})
    html = (
        '<!doctype html><title>app</title><main id="app"><button id="talk">Talk</button></main>'
        '<dialog id="crisis-resources"><h2 id="crisis-heading">Crisis resources</h2>'
        '<button type="button" class="dialog-close">Close</button>'
        '<div id="crisis-fallback"><a href="https://findahelpline.com/">Find a helpline</a></div>'
        '</dialog><script src="/ui/account-gate.js"></script>'
    )
    registered_here(static_page)
    _open(static_page, FakeServer(locked=True, passkeys=1), html)

    lock = static_page.locator("#therapy-lock")
    unlock = static_page.locator("#therapy-lock-passkey")
    crisis = static_page.locator("#therapy-lock-crisis")

    expect(lock).to_be_visible()
    expect(unlock).to_be_visible()
    expect(crisis).to_be_visible()
    expect(unlock).to_be_focused()
    assert "is-quiet" in (crisis.get_attribute("class") or "").split()

    boxes = static_page.evaluate(
        """() => {
          const rect = (sel) => {
            const el = document.querySelector(sel);
            const r = el.getBoundingClientRect();
            return {top: r.top, bottom: r.bottom, left: r.left, right: r.right, width: r.width, height: r.height};
          };
          const sheet = document.querySelector('#therapy-lock');
          return {
            sheet: rect('#therapy-lock'),
            unlock: rect('#therapy-lock-passkey'),
            signin: rect("#therapy-lock a[href^='/signin.html']"),
            crisis: rect('#therapy-lock-crisis'),
            overflow: sheet.scrollWidth > sheet.clientWidth,
          };
        }"""
    )
    assert boxes["overflow"] is False, boxes
    assert boxes["crisis"]["left"] >= boxes["sheet"]["left"]
    assert boxes["crisis"]["right"] <= boxes["sheet"]["right"]
    assert boxes["crisis"]["top"] >= boxes["signin"]["bottom"], boxes
    assert boxes["crisis"]["top"] > boxes["unlock"]["bottom"], boxes
    assert boxes["sheet"]["bottom"] - boxes["crisis"]["bottom"] <= 48, boxes

    crisis.click()
    expect(static_page.locator("#crisis-resources")).to_be_visible()


@pytest.mark.parametrize(("locale", "warning", "width"), [
    ("en", "unsent recordings", 390), ("pt", "gravações não enviadas", 320), ("es", "grabaciones sin enviar", 414),
])
def test_sign_out_warns_before_erasing_unsent_audio_and_keeps_device_preferences(
    static_page: Page, locale: str, warning: str, width: int,
) -> None:
    page = static_page
    page.set_viewport_size({"width": width, "height": 640})
    page.evaluate("locale => localStorage.setItem('uiLanguage', locale)", locale)
    server = FakeServer(pin_set=True)
    _open(page, server, _GATE + '<script src="/ui/transcript-cache.js"></script>')
    page.route("**/api/auth/sign-out", lambda route: route.fulfill(status=200, json={}))
    page.evaluate("""() => {
      TherapyAccountGate.accountId = "one";
      document.dispatchEvent(new Event("therapy:account-changed"));
      localStorage.setItem("acct:one:replyLanguage", "pt");
      window.voiceHasUnsentRecordings = async () => true;
      window.clearSignedOutRecordings = async id => sessionStorage.setItem("cleared", id);
      void TherapyAccountGate.signOut();
    }""")
    expect(page.locator("#therapy-signout")).to_contain_text(warning)
    expect(page.locator("#therapy-signout-cancel")).to_be_focused()
    assert page.locator("#therapy-signout button").evaluate_all(
        "buttons => buttons.length === 2 && buttons.every(b => b.scrollWidth <= b.clientWidth)"
    )
    page.locator("#therapy-signout-cancel").click()
    assert page.evaluate("TherapyAccountGate.signedIn") is True
    assert page.evaluate("sessionStorage.getItem('cleared')") is None
    assert page.evaluate("localStorage.getItem('acct:one:replyLanguage')") == "pt"
    page.evaluate("() => { void TherapyAccountGate.signOut(); }")
    page.locator("#therapy-signout-discard").click()
    page.wait_for_url("**/signin.html")
    assert page.evaluate("sessionStorage.getItem('cleared')") == "one"
    assert page.evaluate("localStorage.getItem('acct:one:replyLanguage')") is None
    assert page.evaluate("localStorage.getItem('uiLanguage')") == locale


@pytest.mark.parametrize("width", [320, 390, 414])
def test_personal_device_defers_first_lock_offer_until_after_turn_two(
    static_page: Page, width: int,
) -> None:
    """Decision 03: confirmed personal devices defer #therapy-lock-offer until after Turn 2,
    keeping the chat unobstructed on arrival and surfacing the offer after two completed turns."""
    page = static_page
    page.set_viewport_size({"width": width, "height": 760})
    server = FakeServer(personal_device=True, completed_turns=0)
    _open(page, server, _GATE + '<script src="/capture-v62/turn.js"></script>')

    # Immediate arrival on personal device: no lock offer yet, chat visible.
    expect(page.locator("#therapy-lock-offer")).to_have_count(0)
    expect(page.locator("#app")).to_be_visible()

    # Turn 1 completes: still deferred.
    page.evaluate("() => { Turn.send(); Turn.complete(); }")
    page.wait_for_timeout(120)
    expect(page.locator("#therapy-lock-offer")).to_have_count(0)

    # Turn 2 completes: offer appears and fits cleanly inside viewport without horizontal overflow.
    page.evaluate("() => { Turn.send(); Turn.complete(); }")
    offer = page.locator("#therapy-lock-offer")
    expect(offer).to_be_visible()
    overflow = offer.evaluate("el => el.scrollWidth - el.clientWidth")
    assert overflow <= 0, f"lock offer overflow at {width}px: {overflow}px"
    page.locator("#therapy-lock-offer-later").click()
    expect(offer).to_have_count(0)


def test_shared_device_and_marked_shared_show_lock_offer_immediately(static_page: Page) -> None:
    """Decision 03: shared devices stay strictly immediate, and marking a personal device
    shared mid-session immediately releases a deferred lock offer."""
    page = static_page
    _open(page, FakeServer(personal_device=False, completed_turns=0))
    expect(page.locator("#therapy-lock-offer")).to_be_visible()
    page.locator("#therapy-lock-offer-later").click()
    expect(page.locator("#therapy-lock-offer")).to_have_count(0)

    # Fresh session on personal device: deferred initially, then marking shared releases offer.
    page.evaluate("() => localStorage.clear()")
    _open(page, FakeServer(personal_device=True, completed_turns=0))
    expect(page.locator("#therapy-lock-offer")).to_have_count(0)
    page.evaluate("() => document.dispatchEvent(new CustomEvent('therapy:device-sharing', { detail: { shared: true } }))")
    expect(page.locator("#therapy-lock-offer")).to_be_visible()


def test_personal_device_with_two_server_turns_shows_lock_offer_on_reopen(
    static_page: Page,
) -> None:
    """Once the account already has >= 2 completed turns on the server, reopening on a personal
    device without a lock shows the offer immediately without needing two more turns."""
    _open(static_page, FakeServer(personal_device=True, completed_turns=2))
    expect(static_page.locator("#therapy-lock-offer")).to_be_visible()


def test_personal_device_after_reload_with_one_server_turn_releases_offer_on_second_turn(
    static_page: Page,
) -> None:
    """Reloading after 1 server turn must release the offer as soon as Turn 2 completes (1 + 1 >= 2)."""
    page = static_page
    server = FakeServer(personal_device=True, completed_turns=1)
    _open(page, server, _GATE + '<script src="/capture-v62/turn.js"></script>')
    expect(page.locator("#therapy-lock-offer")).to_have_count(0)

    # Completing one more turn reaches 2 total and surfaces the offer immediately.
    page.evaluate("() => { Turn.send(); Turn.complete(); }")
    expect(page.locator("#therapy-lock-offer")).to_be_visible()


def test_deferred_lock_offer_waits_for_open_modal_dialog_without_trapping_user(
    static_page: Page,
) -> None:
    """Releasing a deferred lock offer while another modal <dialog> is open must wait until
    the modal closes instead of rendering beneath the top layer and making it inert."""
    page = static_page
    server = FakeServer(personal_device=True, completed_turns=1)
    html = (
        _GATE
        + '<dialog id="other-modal"><button id="close-other" type="button">Close</button></dialog>'
        + '<script src="/capture-v62/turn.js"></script>'
    )
    _open(page, server, html)
    page.evaluate("""() => {
      const dlg = document.getElementById('other-modal');
      document.getElementById('close-other').addEventListener('click', () => dlg.close());
      dlg.showModal();
    }""")
    expect(page.locator("#other-modal")).to_be_visible()

    # Turn 2 completes while #other-modal is open: offer must wait, modal must stay clickable.
    page.evaluate("() => { Turn.send(); Turn.complete(); }")
    page.wait_for_timeout(120)
    expect(page.locator("#therapy-lock-offer")).to_have_count(0)
    assert page.evaluate("() => !document.getElementById('other-modal').inert") is True

    # Closing the modal via real click immediately surfaces the waiting lock offer.
    page.locator("#close-other").click()
    expect(page.locator("#other-modal")).not_to_be_visible()
    expect(page.locator("#therapy-lock-offer")).to_be_visible()


def test_second_tab_releases_deferred_offer_when_marked_shared_or_foregrounded(
    static_page: Page,
) -> None:
    """Marking a device shared in tab 1 (or refreshing /api/auth/me on foreground return)
    must release a deferred lock offer in tab 2."""
    server = FakeServer(personal_device=True, completed_turns=0)
    other = static_page.context.new_page()
    try:
        for p in (static_page, other):
            _open(p, server)
            expect(p.locator("#therapy-lock-offer")).to_have_count(0)

        # Tab 1 marks the device shared; server now reports personal_device=False.
        server.personal_device = False
        static_page.evaluate(
            "() => document.dispatchEvent(new CustomEvent('therapy:device-sharing', { detail: { shared: true } }))"
        )
        expect(static_page.locator("#therapy-lock-offer")).to_be_visible()
        # Tab 2 learns via BroadcastChannel and opens the offer immediately too.
        expect(other.locator("#therapy-lock-offer")).to_be_visible()
        static_page.locator("#therapy-lock-offer-later").click()
        other.locator("#therapy-lock-offer-later").click()

        # Also verify foreground return refreshes /api/auth/me even without BroadcastChannel event
        # (e.g. device marked shared or turns completed from another browser/device).
        tab3 = static_page.context.new_page()
        try:
            tab3.add_init_script("localStorage.clear();")
            server.personal_device = True
            server.completed_turns = 0
            _open(tab3, server)
            expect(tab3.locator("#therapy-lock-offer")).to_have_count(0)
            tab3.evaluate("() => window.__setHidden(true)")
            server.personal_device = False
            tab3.evaluate("() => window.__setHidden(false)")
            expect(tab3.locator("#therapy-lock-offer")).to_be_visible()
        finally:
            tab3.close()
    finally:
        other.close()


def test_foreground_refresh_neither_double_counts_turn_one_nor_erases_turn_two_or_fails_on_503(
    static_page: Page,
) -> None:
    """Sol R2 regressions:
    1. Turn 1 counted by /api/auth/me on foreground refresh BEFORE the local Turn.complete()
       arrives must NOT double-count Turn 1 as Turn 2.
    2. An older /api/auth/me response (completed_turns=1) arriving AFTER Turn 2 while the
       offer waits behind a modal must NOT erase Turn 2 when the modal closes.
    3. Completing Turn 2 while hidden and returning with /api/auth/me returning 503 must
       still release the due lock offer from the local count."""
    page = static_page
    html = (
        _GATE
        + '<dialog id="other-modal"><button id="close-other" type="button">Close</button></dialog>'
        + '<script src="/capture-v62/turn.js"></script>'
    )

    # Case 1: Initial load at 0 turns. User sends Turn 1, goes hidden, server persists Turn 1
    # (completed_turns=1), user returns (foreground refresh sees 1), THEN Turn.complete() arrives
    # for Turn 1 -> total must stay 1 (still deferred), NOT 2!
    server = FakeServer(personal_device=True, completed_turns=0)
    _open(page, server, html)
    expect(page.locator("#therapy-lock-offer")).to_have_count(0)
    page.evaluate("() => window.__setHidden(true)")
    server.completed_turns = 1
    page.evaluate("() => window.__setHidden(false)")
    page.wait_for_timeout(120)
    page.evaluate("() => { Turn.send(); Turn.complete(); }")
    page.wait_for_timeout(120)
    expect(page.locator("#therapy-lock-offer")).to_have_count(0)

    # Case 2: Open modal, start a delayed foreground refresh (returning stale completed_turns=1),
    # complete Turn 2 locally while modal is open, let stale refresh resolve, then close modal ->
    # offer MUST still appear!
    held_me: list[Route] = []

    def _intercept_me(route: Route) -> None:
        if route.request.url.split("localhost", 1)[1].split("?", 1)[0] == "/api/auth/me":
            held_me.append(route)
            return
        server.handle(route)

    page.unroute("**/api/auth/**")
    page.route("**/api/auth/**", _intercept_me)
    page.evaluate("""() => {
      const dlg = document.getElementById('other-modal');
      document.getElementById('close-other').addEventListener('click', () => dlg.close());
      dlg.showModal();
    }""")
    page.evaluate("() => window.__setHidden(true)")
    page.evaluate("() => window.__setHidden(false)")
    _until(page, lambda: len(held_me) >= 1)
    # Turn 2 completes locally while modal is open and stale refresh is in flight.
    page.evaluate("() => { Turn.send(); Turn.complete(); }")
    held_me.pop(0).fulfill(
        status=200,
        content_type="application/json",
        body=json.dumps({**server.me(), "completed_turns": 1}),
    )
    page.wait_for_timeout(100)
    expect(page.locator("#therapy-lock-offer")).to_have_count(0)
    page.locator("#close-other").click()
    expect(page.locator("#therapy-lock-offer")).to_be_visible()
    page.locator("#therapy-lock-offer-later").click()
    expect(page.locator("#therapy-lock-offer")).to_have_count(0)

    # Case 3: Fresh page (0 turns), hidden during Turn 1 & Turn 2, /api/auth/me returns 503 on
    # foreground return -> due offer must STILL open from the local turn count.
    page2 = static_page.context.new_page()
    try:
        page2.add_init_script("localStorage.clear();")
        server3 = FakeServer(personal_device=True, completed_turns=0)
        _open(page2, server3, html)
        expect(page2.locator("#therapy-lock-offer")).to_have_count(0)
        page2.evaluate("() => window.__setHidden(true)")
        page2.evaluate("() => { Turn.send(); Turn.complete(); Turn.send(); Turn.complete(); }")
        server3.unreachable = True
        page2.evaluate("() => window.__setHidden(false)")
        expect(page2.locator("#therapy-lock-offer")).to_be_visible()
    finally:
        page2.close()
