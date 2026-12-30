"""The owner invites people and switches their accounts off and on from the app.

"Invites & accounts" in the "…" menu is the owner's alone: an invited account
and a browser with accounts off never see it, and the gate loads its code only
for the owner. The sheet is checked at the phone widths it ships to.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import ORIGIN, AppHarness, wait_for_client

pytestmark = pytest.mark.dom

STATIC = Path(__file__).parents[3] / "src/therapy/server/static"

_SHEET = "#owner-accounts"
_MENU_ITEM = ".sheet.show button.opt[data-id='owner-accounts']"
_TOKEN = "Xq3v9-8sLpQwZt2rM4nB6cD0eF1gH5jK7lA9sD3fG2h"
_LONG_EMAIL = "someone.with-a-rather-long-address@a-very-long-family-domain.example"


@dataclass
class FakeOwnerServer:
    owner: bool
    invitations: list[dict[str, object]] = field(
        default_factory=list[dict[str, object]]
    )
    accounts: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    calls: list[str] = field(default_factory=list[str])
    minted: int = 0

    def __post_init__(self) -> None:
        self.invitations.append(self._invitation("inv-old"))
        self.invitations.append({**self._invitation("inv-used"), "state": "used"})
        self.accounts.extend(
            [
                {
                    "id": "acct_owner",
                    "owner": True,
                    "disabled": False,
                    "emails": ["me@x.test"],
                    "created_at": "2026-11-01T10:00:00+00:00",
                    "erase": None,
                },
                {
                    "id": "acct_friend",
                    "owner": False,
                    "disabled": False,
                    "emails": [_LONG_EMAIL],
                    "created_at": "2026-11-20T10:00:00+00:00",
                    "erase": None,
                },
                {
                    "id": "acct_gone",
                    "owner": False,
                    "disabled": True,
                    "emails": [],
                    "created_at": "2026-11-21T10:00:00+00:00",
                    "erase": "interrupted",
                },
            ]
        )

    @staticmethod
    def _invitation(invitation_id: str) -> dict[str, object]:
        return {
            "id": invitation_id,
            "owner": False,
            "state": "pending",
            "created_at": "2026-12-01T10:00:00+00:00",
            "expires_at": "2026-12-08T10:00:00+00:00",
        }

    def me(self) -> dict[str, object]:
        return {
            "mode": "required",
            "signed_in": True,
            "account_id": "acct_owner",
            "owner": self.owner,
            "locked": False,
            "pin_set": True,
            "passkeys": 0,
            "recently_unlocked": True,
            "lock_after_seconds": 300,
        }

    def handle(self, route: Route) -> None:
        request = route.request
        path = request.url.split("localhost", 1)[1].split("?", 1)[0]
        self.calls.append(f"{request.method} {path}")
        status, body = self._answer(request.method, path)
        route.fulfill(
            status=status, content_type="application/json", body=json.dumps(body)
        )

    def _answer(self, method: str, path: str) -> tuple[int, object]:
        if path in {"/api/auth/me", "/api/auth/presence"}:
            return 200, self.me()
        if not self.owner:
            return 403, {"detail": "not_available_for_account"}
        if path == "/api/auth/invitations" and method == "GET":
            return 200, {"invitations": self.invitations}
        if path == "/api/auth/invitations" and method == "POST":
            self.minted += 1
            invitation = {
                **self._invitation(f"inv-new-{self.minted}"),
                "created_at": "2026-12-09T10:00:00+00:00",
                "expires_at": "2026-12-16T10:00:00+00:00",
            }
            self.invitations.append(invitation)
            return 200, {
                "id": invitation["id"],
                "url": f"https://therapy.example/signin.html#invite={_TOKEN}{self.minted}",
                "expires_at": invitation["expires_at"],
            }
        if (
            match := re.fullmatch(r"/api/auth/invitations/([\w-]+)", path)
        ) and method == "DELETE":
            for row in self.invitations:
                if row["id"] == match[1] and row["state"] == "pending":
                    row["state"] = "revoked"
                    return 200, {"revoked": match[1]}
            return 404, {"detail": "Invitation not found"}
        if path == "/api/auth/accounts":
            return 200, {"accounts": self.accounts}
        if match := re.fullmatch(r"/api/auth/accounts/(\w+)/(disable|enable)", path):
            [row] = [row for row in self.accounts if row["id"] == match[1]]
            if row["owner"]:
                return 409, {"detail": "The owner's account cannot be disabled"}
            row["disabled"] = match[2] == "disable"
            return 200, {f"{match[2]}d": match[1]}
        return 404, {"detail": "Not Found"}


def _gated_index(route: Route) -> None:
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    route.fulfill(
        status=200,
        content_type="text/html",
        body=html.replace(
            "<script src=", '<script src="/ui/account-gate.js"></script><script src=', 1
        ),
    )


def _signed_in(app: AppHarness, *, owner: bool) -> FakeOwnerServer:
    server = FakeOwnerServer(owner=owner)
    page = app.page
    page.route(ORIGIN, _gated_index)
    page.route("**/api/auth/**", server.handle)
    page.goto(ORIGIN)
    wait_for_client(page)
    page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
    return server


def _open_menu(page: Page) -> None:
    page.locator("#more").click()
    expect(page.locator(".sheet.show")).to_be_visible()


def _open_sheet(page: Page) -> None:
    _open_menu(page)
    page.locator(_MENU_ITEM).click()
    expect(page.locator(_SHEET)).to_be_visible()
    expect(page.locator(f"{_SHEET} [data-account-id='acct_friend']")).to_be_visible()


def _loaded(page: Page) -> list[str]:
    return cast(
        list[str],
        page.evaluate(
            "() => performance.getEntriesByType('resource').map((e) => new URL(e.name).pathname)"
        ),
    )


def test_the_menu_offers_invites_and_accounts_to_the_owner(app: AppHarness) -> None:
    _signed_in(app, owner=True)

    _open_menu(app.page)

    item = app.page.locator(_MENU_ITEM)
    expect(item).to_be_visible()
    expect(item.locator(".ot")).to_have_text("Invites & accounts")


def test_an_invited_account_never_sees_or_loads_it(app: AppHarness) -> None:
    server = _signed_in(app, owner=False)

    _open_menu(app.page)

    expect(
        app.page.locator(".sheet.show button.opt[data-id='sign-out']")
    ).to_be_visible()
    expect(app.page.locator(_MENU_ITEM)).to_have_count(0)
    assert "/ui/owner-accounts.js" not in _loaded(app.page)
    assert not [
        call for call in server.calls if "/invitations" in call or "/accounts" in call
    ]


def test_with_accounts_off_there_is_no_invites_item(app: AppHarness) -> None:
    _open_menu(app.page)

    expect(app.page.locator(".sheet.show button.opt").first).to_be_visible()
    expect(app.page.locator(_MENU_ITEM)).to_have_count(0)


def test_a_new_invite_shows_its_link_to_copy_and_revoking_removes_it(
    app: AppHarness,
) -> None:
    server = _signed_in(app, owner=True)
    app.page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    page = app.page
    _open_sheet(page)
    sheet = page.locator(_SHEET)
    expect(sheet.locator("[data-invitation-id]")).to_have_count(1)
    expect(sheet.locator("[data-invitation-id='inv-used']")).to_have_count(0)

    sheet.get_by_role("button", name="Create invite link").click()

    url = f"https://therapy.example/signin.html#invite={_TOKEN}1"
    link = sheet.locator(".owner-invite-url")
    expect(link).to_have_value(url)
    copy = sheet.locator(".owner-invite .owner-action").first
    expect(copy).to_have_text("Copy link")
    copy.click()
    expect(copy).to_have_text("Copied")
    assert page.evaluate("() => navigator.clipboard.readText()") == url
    expect(sheet.locator("[data-invitation-id]")).to_have_count(2)
    new_row = sheet.locator("[data-invitation-id='inv-new-1']")
    expect(new_row).to_contain_text("Expires")

    # Ending a link already sent takes a second press that says what it does.
    new_row.get_by_role("button", name="Revoke").click()
    expect(new_row).to_be_visible()
    new_row.get_by_role("button", name="Press again to revoke").click()

    expect(new_row).to_have_count(0)
    expect(link).to_be_hidden()
    assert "DELETE /api/auth/invitations/inv-new-1" in server.calls
    expect(sheet.locator("[data-invitation-id]")).to_have_count(1)


def test_share_offers_the_link_where_the_browser_can_share(app: AppHarness) -> None:
    app.page.add_init_script(
        "navigator.share = (data) => { window.shared = data; return Promise.resolve(); };"
    )
    _signed_in(app, owner=True)
    _open_sheet(app.page)
    sheet = app.page.locator(_SHEET)

    sheet.get_by_role("button", name="Create invite link").click()
    sheet.get_by_role("button", name="Share").click()

    app.page.wait_for_function("() => window.shared !== undefined")
    shared = cast(dict[str, str], app.page.evaluate("() => window.shared"))
    assert shared["url"] == f"https://therapy.example/signin.html#invite={_TOKEN}1"


def test_no_share_button_where_the_browser_cannot_share(app: AppHarness) -> None:
    app.page.add_init_script(
        "delete Navigator.prototype.share; delete navigator.share;"
    )
    _signed_in(app, owner=True)
    _open_sheet(app.page)
    sheet = app.page.locator(_SHEET)

    sheet.get_by_role("button", name="Create invite link").click()

    expect(sheet.get_by_role("button", name="Copy link")).to_be_visible()
    expect(sheet.get_by_role("button", name="Share")).to_have_count(0)


def test_the_owner_disables_and_enables_an_invited_account(app: AppHarness) -> None:
    server = _signed_in(app, owner=True)
    _open_sheet(app.page)
    sheet = app.page.locator(_SHEET)
    expect(sheet.locator("[data-account-id='acct_owner']")).to_have_count(0)
    friend = sheet.locator("[data-account-id='acct_friend']")
    expect(friend).to_contain_text(_LONG_EMAIL)
    expect(friend.locator(".owner-status")).to_have_text("Active")

    # Switching someone off takes a second press that says what it does.
    friend.get_by_role("button", name="Disable").click()
    expect(friend.locator(".owner-status")).to_have_text("Active")
    assert "POST /api/auth/accounts/acct_friend/disable" not in server.calls
    friend.get_by_role("button", name="Press again to disable").click()

    expect(friend.locator(".owner-status")).to_have_text("Disabled")
    assert "POST /api/auth/accounts/acct_friend/disable" in server.calls

    friend.get_by_role("button", name="Enable").click()

    expect(friend.locator(".owner-status")).to_have_text("Active")
    expect(friend.get_by_role("button", name="Disable")).to_be_visible()
    assert "POST /api/auth/accounts/acct_friend/enable" in server.calls
    erasing = sheet.locator("[data-account-id='acct_gone']")
    expect(erasing.locator(".owner-status")).to_have_text("Being erased")
    expect(erasing.get_by_role("button")).to_have_count(0)


_CONTAINED = """(root) => {
    const out = [];
    const doc = document.documentElement;
    if (doc.scrollWidth > doc.clientWidth) out.push(`page ${doc.scrollWidth} > ${doc.clientWidth}`);
    if (root.scrollWidth > root.clientWidth) out.push(`sheet ${root.scrollWidth} > ${root.clientWidth}`);
    const sheet = root.getBoundingClientRect();
    if (sheet.left < -0.5 || sheet.right > innerWidth + 0.5) out.push('sheet outside viewport');
    for (const el of root.querySelectorAll('*')) {
      if (!el.checkVisibility() || el.closest('svg') && el.tagName !== 'svg') continue;
      const r = el.getBoundingClientRect();
      if (!r.width && !r.height) continue;
      const parent = el.parentElement;
      const box = parent.getBoundingClientRect();
      const label = `${el.tagName}.${el.className}`;
      if (r.left < box.left - 0.5 || r.right > box.right + 0.5) out.push(`${label} x`);
      if (parent !== root && (r.top < box.top - 0.5 || r.bottom > box.bottom + 0.5)) out.push(`${label} y`);
      if (el.scrollWidth > el.clientWidth + 1 && getComputedStyle(el).overflowX === 'visible'
          && el.tagName !== 'INPUT') out.push(`${label} overflows`);
    }
    return out;
}"""


@pytest.mark.parametrize("width", [320, 414])
def test_the_sheet_fits_a_phone(app: AppHarness, width: int) -> None:
    app.page.set_viewport_size({"width": width, "height": 780})
    app.page.add_init_script("navigator.share = () => Promise.resolve();")
    _signed_in(app, owner=True)
    _open_sheet(app.page)
    sheet = app.page.locator(_SHEET)
    sheet.get_by_role("button", name="Create invite link").click()
    expect(sheet.locator(".owner-invite-url")).to_be_visible()
    expect(sheet.get_by_role("button", name="Share")).to_be_visible()

    problems = sheet.evaluate(_CONTAINED)

    assert problems == [], problems
    tap = sheet.evaluate("(el) => getComputedStyle(el).webkitTapHighlightColor")
    assert tap == "rgba(0, 0, 0, 0)"
    for name in ("Create invite link", "Copy link", "Share"):
        box = sheet.get_by_role("button", name=name).bounding_box()
        assert box is not None, name
        assert box["height"] >= 44, (name, box)
