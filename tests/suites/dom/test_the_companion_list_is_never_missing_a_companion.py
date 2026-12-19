"""The companion picker never offers a list with a companion missing from it.

The list is built one companion at a time, each waiting on its own manifest
over the network, and it is built into the same array the picker reads from.
Between the first push and the last there is a window where that array holds
some of the companions — and the picker opens on whatever it finds, with no
sign that anything is missing. There is nothing to retry and nothing to wait
for: the sheet closes on a choice and the companion who was still loading was
simply never there.

Seen in the browser lane on 2026-07-26, where the picker offered one companion
instead of two — never on its own, only under a loaded machine, which is
exactly the shape of a race against a fetch. Reproduced here by holding one
manifest back, which is the same window held open.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from playwright.sync_api import Route, expect

from tests.suites.dom.harness import AppHarness

pytestmark = [pytest.mark.dom]

NICO_MANIFEST = (
    Path(__file__).parents[3]
    / "src"
    / "therapy"
    / "server"
    / "static"
    / "avatars"
    / "nico"
    / "manifest.json"
)


class _SlowCompanion:
    """Nico's manifest, held back until the test lets it through.

    A held request rather than a broken one: a companion who fails to load is a
    different story with a different answer, and it is not the one that bit.
    """

    def __init__(self) -> None:
        self._held: Route | None = None

    def hold(self, app: AppHarness) -> None:
        app.page.route("**/avatars/nico/manifest.json", self._catch)

    def _catch(self, route: Route) -> None:
        self._held = route

    def is_still_loading(self) -> bool:
        return self._held is not None

    def arrives(self) -> None:
        assert self._held is not None, "nico's manifest was never asked for"
        self._held.fulfill(
            status=200,
            content_type="application/json",
            body=NICO_MANIFEST.read_bytes(),
        )
        self._held = None


def _open_the_companion_picker(app: AppHarness) -> None:
    app.page.locator("#avatar-pick").click()
    # Long enough for a sheet that was going to open to have opened.
    app.page.wait_for_timeout(300)


def _companions_on_offer(app: AppHarness) -> int:
    return app.page.locator(".sheet .opt.persona").count()


@pytest.mark.parametrize("legacy_id", ["alder", "rowan"])
@pytest.mark.parametrize("width", [320, 360, 390, 414, 1280])
def test_a_saved_companion_uses_nicos_pack_and_fits_in_the_picker(
    app: AppHarness, legacy_id: str, width: int
) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 844})
    page.evaluate("(id) => localStorage.setItem('avatar', id)", legacy_id)
    with page.expect_request("**/avatars/nico/manifest.json", timeout=10_000):
        page.reload()

    expect(page.locator("html")).to_have_attribute("data-persona", "nico")
    expect(page.locator("#avatar-name")).to_have_text("Nico")
    expect(page.locator("#avatar-chip")).to_have_attribute(
        "src", re.compile(r"^/avatars/nico/portrait-sm(?:-holiday)?\.webp$")
    )
    assert page.evaluate("() => localStorage.getItem('avatar')") == "nico"
    assert (
        page.evaluate(
            "() => getComputedStyle(document.documentElement)"
            ".getPropertyValue('--accent').trim().toUpperCase()"
        )
        == "#C08457"
    )

    page.locator("#avatar-pick").click()
    sheet = page.locator(".sheet")
    expect(sheet).to_be_visible()
    rows = sheet.locator(".opt.persona")
    expect(rows.locator(".ot")).to_have_text(["Luna", "Nico"])
    expect(sheet.locator('.opt.persona[data-id="nico"]')).to_have_attribute(
        "aria-checked", "true"
    )
    assert rows.evaluate_all(
        """rows => rows.every(row => {
            const bounds = row.getBoundingClientRect();
            const sheet = row.closest(".sheet").getBoundingClientRect();
            return bounds.left >= sheet.left && bounds.right <= sheet.right &&
                sheet.left >= 0 && sheet.right <= document.documentElement.clientWidth &&
                [...row.children].every(child => {
                    const box = child.getBoundingClientRect();
                    return box.left >= bounds.left && box.right <= bounds.right &&
                        box.top >= bounds.top && box.bottom <= bounds.bottom &&
                        child.scrollWidth <= child.clientWidth + 1;
                });
        })"""
    ), f"companion picker overflow at {width}px"


def test_the_picker_does_not_offer_me_half_the_companions(
    app: AppHarness,
) -> None:
    """The point: what the picker shows me is all of who I can talk to.

    A list one companion short reads as complete — there is no spinner, no
    "and one more loading", and no second chance once I have chosen from it.
    The one who was still loading is not late from where I am standing; they do
    not exist.
    """
    nico = _SlowCompanion()
    nico.hold(app)
    app.reopen()

    _open_the_companion_picker(app)

    assert nico.is_still_loading(), (
        "the manifest this test holds back arrived anyway, so nothing was raced"
    )
    assert _companions_on_offer(app) != 1, (
        "the picker offered me one companion while the other was still loading"
    )


def test_the_picker_still_opens_when_a_companion_never_loads(
    app: AppHarness,
) -> None:
    """The other inverse: a wait that cannot end is not a fix either.

    Waiting for a companion whose manifest is never coming would trade a list
    with someone missing for a button that does nothing at all, which is worse:
    at least the short list did something. So the wait is bounded, and a
    companion who has not answered in time is still on the list — under their
    own name, because their name is in the list I already have.
    """
    nico = _SlowCompanion()
    nico.hold(app)
    app.reopen()

    _open_the_companion_picker(app)

    expect(app.page.locator(".sheet .opt.persona")).to_have_count(2, timeout=10_000)


def test_the_companion_who_was_loading_is_there_once_they_have_loaded(
    app: AppHarness,
) -> None:
    """The inverse: waiting is only right if the wait ends.

    A picker that refused to open at all, or that gave up on the companion it
    was waiting for, would pass the test above and cost me the companion just
    as completely.
    """
    nico = _SlowCompanion()
    nico.hold(app)
    app.reopen()
    _open_the_companion_picker(app)

    nico.arrives()

    expect(app.page.locator(".sheet .opt.persona")).to_have_count(2, timeout=5_000)
