"""The first screen and the companions' list stay whole on a laptop.

A companion's line slipped under its picture, and a short window cut the portrait and the
hint that says how to talk.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


@pytest.mark.parametrize("width", [320, 360, 375, 390, 414, 1366])
def test_every_companions_line_stays_under_its_name(app: AppHarness, width: int) -> None:
    app.page.set_viewport_size({"width": width, "height": 800})
    app.page.locator("#avatar-pick").click()
    rows = app.page.locator(".sheet.show .opt.persona")
    expect(rows).to_have_count(2)

    for row in rows.all():
        image, name, line, whole = row.evaluate(
            """row => [...['img', '.ot', '.od'].map(part => row.querySelector(part)), row].map(part => {
              const {left, right, bottom} = part.getBoundingClientRect(); return {left, right, bottom}; })"""
        )
        assert abs(line["left"] - name["left"]) <= 1, (width, name, line)
        assert line["left"] >= image["right"], (width, image, line)
        assert line["bottom"] <= whole["bottom"], (width, line, whole)


@pytest.mark.parametrize(("width", "height"), [
    (853, 390), (911, 422), (1024, 468), (960, 510), (1093, 506), (1280, 585), (1366, 633), (1920, 945),
])
def test_a_short_window_shows_the_whole_first_screen(app: AppHarness, width: int, height: int) -> None:
    """Laptop windows at 100, 125 and 150 %, less the browser's own bars."""
    app.page.set_viewport_size({"width": width, "height": height})
    app.page.wait_for_timeout(400)
    box = app.page.evaluate(
        """() => Object.fromEntries(['.app-header', '#avatar-frame .breath-ring', '#avatar-tagline', '#talk-hint', '#composer']
          .map(selector => { const {top, bottom} = document.querySelector(selector).getBoundingClientRect();
            return [selector, [Math.round(top), Math.round(bottom)]]; }))"""
    )

    order = [box[name] for name in (".app-header", "#avatar-frame .breath-ring", "#avatar-tagline", "#talk-hint", "#composer")]
    assert all(above[1] <= below[0] for above, below in zip(order, order[1:], strict=False)), box
    assert box["#composer"][1] <= height, box
