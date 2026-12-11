"""Desktop responsiveness (§8.13): the app is served over the web and opens in
desktop browsers, where before the rebuild it was a phone column with empty
margins — the sessions slide-over never became the persistent rail the width
affords.

Mobile-first is right and stays. These pin the ≥60rem desktop contract and, as
the inverse that guards it, that the 390px phone layout is untouched. Viewports
are set explicitly so the assertions do not depend on the harness default.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

# 1024px clears the 60rem (960px) breakpoint; 390px is the phone the shots pin.
DESKTOP_WIDTH = 1024
PHONE_WIDTH = 390
SESSIONS = "#sessions-panel"

# A rail with nothing in it proves only that a column exists. Seed real
# conversations so the docked rail can be shown carrying them, and so the
# screenshot verifies the fix instead of a failed /api/sessions fetch.
_SESSIONS: list[dict[str, object]] = [
    {
        "id": "sess-sleep",
        "started_at": "2026-07-19T21:00:00+00:00",
        "ended_at": "2026-07-19T21:20:00+00:00",
        "title": "Sleeping badly this week",
        "preview": "I keep replaying the same argument.",
        "turn_count": 2,
    },
    {
        "id": "sess-interview",
        "started_at": "2026-07-18T09:00:00+00:00",
        "ended_at": "2026-07-18T09:40:00+00:00",
        "title": "The interview",
        "preview": "It went better than I feared.",
        "turn_count": 6,
    },
]


def test_desktop_shows_sessions_as_a_persistent_rail(app: AppHarness) -> None:
    """A pin: above 60rem the sessions list is a persistent left rail.

    Before the fix the aside stayed the off-canvas slide-over at every width —
    marked ``aria-hidden`` and translated off the left edge — so a desktop viewer
    saw empty margin where a rail belongs. A rail is a landmark, not a hidden
    dialog, and it sits on-screen at the left.
    """
    app.api["/api/sessions"] = {"sessions": _SESSIONS}
    app.page.set_viewport_size({"width": DESKTOP_WIDTH, "height": 800})

    assert app.page.get_attribute(SESSIONS, "aria-hidden") != "true", (
        "the sessions rail is still marked hidden at desktop width"
    )
    box = app.page.locator(SESSIONS).bounding_box()
    assert box is not None, "the sessions rail is not rendered at desktop"
    assert box["x"] >= 0, f"the sessions panel is off-canvas at desktop: {box!r}"
    assert box["x"] + box["width"] <= DESKTOP_WIDTH, (
        f"the sessions rail overflows the viewport: {box!r}"
    )
    # Docking opens the rail and refreshes it, so the seeded conversations must
    # land in the rail itself — a rail that lists nothing is just empty margin.
    cards = app.page.locator(f"{SESSIONS} .session-card")
    expect(cards).to_have_count(len(_SESSIONS))
    expect(app.page.locator(SESSIONS)).to_contain_text("Sleeping badly this week")
    app.screenshot("desktop-sessions-rail")


def test_desktop_header_controls_keep_their_natural_width(app: AppHarness) -> None:
    """A pin: docked, the header controls keep their natural width.

    The header lays its controls out in a grid whose middle column absorbs slack.
    With the rail docked the threads button is gone, so before the fix the speaker
    toggle fell into that middle column and grew to fill it — a control changing
    size because a sibling was hidden, which the header's own rule forbids
    ("layout must not be a function of state"). An icon button is about one icon
    wide however wide the bar gets.
    """
    app.api["/api/sessions"] = {"sessions": _SESSIONS}
    app.page.set_viewport_size({"width": DESKTOP_WIDTH, "height": 800})
    # The rail must actually be docked, or the precondition (a hidden threads
    # button) is not in play and the test proves nothing.
    expect(app.page.locator(f"{SESSIONS} .session-card").first).to_be_visible()
    assert app.page.get_attribute("#history", "class") is not None
    assert not app.page.locator("#history").is_visible(), (
        "the threads button is still shown, so the rail did not dock"
    )

    speaker = app.page.locator("#speaker").bounding_box()
    assert speaker is not None, "the speaker toggle is not rendered"
    # A natural icon button is ~2.75rem (44px); stretched across the middle column
    # it is many times that. 80px leaves room for padding without admitting a bar.
    assert speaker["width"] <= 80, (
        f"the speaker toggle stretched across the header: {speaker!r}"
    )


def test_phone_keeps_the_sessions_slide_over_closed(app: AppHarness) -> None:
    """The inverse guard: at 390px sessions stays the closed off-canvas slide-over.

    A persistent rail would not be ``aria-hidden``; the closed phone slide-over
    is. This is what fails if the desktop rail leaks down into the phone layout
    the spec requires to stay byte-identical.
    """
    app.page.set_viewport_size({"width": PHONE_WIDTH, "height": 800})

    assert app.page.get_attribute(SESSIONS, "aria-hidden") == "true", (
        "the phone sessions slide-over is no longer closed"
    )
