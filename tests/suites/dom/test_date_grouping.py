"""`ui/dates.js` — the one recency rule every dated list in the app shares.

The first tests in this lane, chosen because the module is small, is shared by
two screens, and carries the stored-timezone obligation that makes it worth testing at
DOM level at all: grouping happens in the *stored* timezone, not the browser's.
Those two agree while the zone is auto-detected and diverge the moment the
owner sets one by hand — a divergence no Python test can observe and no
browser journey isolates.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom


def test_a_calendar_day_apart_is_yesterday_not_twenty_four_hours(
    load_ui: Callable[..., Page],
) -> None:
    """Late last night is "yesterday", not "today" with hours to spare.

    Elapsed-hours arithmetic would call 23:50 yesterday "today" for most of the
    morning, which is the shape of bug that makes a history list look like it
    lost a session.
    """
    page = load_ui("ui/dates.js")
    groups = page.evaluate(
        """() => {
        const at = (h, m, dayOffset) => {
            const d = new Date();
            d.setDate(d.getDate() + dayOffset);
            d.setHours(h, m, 0, 0);
            return d.toISOString();
        };
        return {
            justNow: window.DateGroups.group(at(new Date().getHours(), 0, 0)),
            lateYesterday: window.DateGroups.group(at(23, 50, -1)),
            earlyToday: window.DateGroups.group(at(0, 5, 0)),
        };
    }"""
    )
    assert groups["justNow"] == "today"
    assert groups["earlyToday"] == "today"
    assert groups["lateYesterday"] == "yesterday", (
        "23:50 yesterday grouped as "
        f"{groups['lateYesterday']!r}; the rule is counting elapsed hours "
        "rather than calendar days"
    )


def test_the_week_boundary_puts_the_seventh_day_in_earlier(
    load_ui: Callable[..., Page],
) -> None:
    """Off-by-one at the boundary is the whole risk in a four-branch function."""
    page = load_ui("ui/dates.js")
    groups = page.evaluate(
        """() => {
        const daysAgo = (n) => {
            const d = new Date();
            d.setDate(d.getDate() - n);
            d.setHours(12, 0, 0, 0);
            return window.DateGroups.group(d.toISOString());
        };
        return { two: daysAgo(2), six: daysAgo(6), seven: daysAgo(7), thirty: daysAgo(30) };
    }"""
    )
    assert groups["two"] == "thisWeek"
    assert groups["six"] == "thisWeek"
    assert groups["seven"] == "earlier"
    assert groups["thirty"] == "earlier"


def test_grouping_follows_the_stored_zone_not_the_browser(
    load_ui: Callable[..., Page],
) -> None:
    """The stored-zone obligation, and the reason this module exists rather than a helper.

    An instant that is still today in Auckland is already yesterday in Los
    Angeles. The owner's stored zone decides, so setting it has to move the
    row — otherwise "Today" silently means "today where the laptop is", which
    is wrong precisely for the traveller the setting was added for.

    `dayDifference` is measured against *now*, so whether one instant sits a
    different number of civil days back in each zone depends on the hour it is
    when this runs. A fixed probe made this pass for nineteen hours a day and
    fail for the other five; the probe is chosen rather than assumed.
    """
    page = load_ui("ui/dates.js")
    result = page.evaluate(
        """() => {
        const zones = ["Pacific/Auckland", "America/Los_Angeles"];
        const civilDate = (zone, instant) => new Intl.DateTimeFormat("en-CA", {
            timeZone: zone, year: "numeric", month: "2-digit", day: "2-digit",
        }).format(instant);
        // Whether the two zones are on different calendar dates at all. It is
        // the *change* in this between the probe and now that puts them a
        // different number of days apart, which is what the test needs.
        const split = (instant) =>
            civilDate(zones[0], instant) !== civilDate(zones[1], instant);

        const now = new Date();
        let probe = null;
        for (let hour = 0; hour < 24 && probe === null; hour += 1) {
            const candidate = new Date(now);
            candidate.setUTCDate(candidate.getUTCDate() - 1);
            candidate.setUTCHours(hour, 0, 0, 0);
            if (split(candidate) !== split(now)) probe = candidate;
        }
        if (probe === null) return { probe: null };

        const seen = { probe: probe.toISOString() };
        for (const zone of zones) {
            window.DateGroups.setTimezone(zone);
            seen[zone] = {
                zone: window.DateGroups.timezone(),
                days: window.DateGroups.dayDifference(probe),
            };
        }
        return seen;
    }"""
    )
    # The zones are nineteen hours apart, so some hour of yesterday always
    # qualifies. None doing so would mean the search, not the grouping, broke.
    assert result["probe"] is not None, "no instant the two zones disagree about"
    assert result["Pacific/Auckland"]["zone"] == "Pacific/Auckland"
    assert result["America/Los_Angeles"]["zone"] == "America/Los_Angeles"
    assert (
        result["Pacific/Auckland"]["days"] != result["America/Los_Angeles"]["days"]
    ), (
        "both zones report the same civil-day distance for one instant, so the "
        "stored zone is not reaching the grouping and the setting is decorative"
    )


def test_an_unusable_zone_falls_back_instead_of_taking_the_list_down(
    load_ui: Callable[..., Page],
) -> None:
    """The inverse: a bad stored value must not throw inside every render.

    `setTimezone` validates before adopting precisely so a corrupt setting
    degrades to local time. If that check is ever removed, grouping starts
    throwing from inside the history browser rather than here.
    """
    page = load_ui("ui/dates.js")
    result = page.evaluate(
        """() => {
        window.DateGroups.setTimezone("Pacific/Auckland");
        window.DateGroups.setTimezone("Not/AZone");
        const d = new Date();
        d.setHours(12, 0, 0, 0);
        return { kept: window.DateGroups.timezone(), group: window.DateGroups.group(d.toISOString()) };
    }"""
    )
    assert result["kept"] == "Pacific/Auckland", (
        f"an unusable zone was adopted ({result['kept']!r}); every list render "
        "will now throw"
    )
    assert result["group"] == "today"


def test_an_unparseable_date_groups_as_earlier_rather_than_throwing(
    load_ui: Callable[..., Page],
) -> None:
    """Inverse: bad data from the API lands in a bucket, not in an exception."""
    page = load_ui("ui/dates.js")
    groups = page.evaluate(
        """() => ["", "not-a-date", null, undefined].map(
            (v) => window.DateGroups.group(v))"""
    )
    assert groups == ["earlier"] * 4, groups
