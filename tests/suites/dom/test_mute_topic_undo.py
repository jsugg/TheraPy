"""Mute-topic Undo toast and Muted topics settings controls across widths, themes, and locales."""

from __future__ import annotations

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_check_ins import (
    _channel,  # pyright: ignore[reportPrivateUsage]
    _job,  # pyright: ignore[reportPrivateUsage]
    open_check_ins,
    stub_check_ins,
)

pytestmark = pytest.mark.dom

_SOON = "2026-07-22T18:00:00Z"


def _waiting_message(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "m1",
        "job_id": "j1",
        "channel": "check_in",
        "created_at": "2026-07-20T18:00:00Z",
        "about": "Running",
        "message": "Want to talk about Running?",
        "notified": False,
    }
    base.update(overrides)
    return base


def _set_locale_and_theme(
    app: AppHarness, *, locale: str = "en", theme: str = "dark", width: int = 390
) -> None:
    app.page.set_viewport_size({"width": width, "height": 844})
    app.page.evaluate(
        "([locale, theme]) => { I18n.setLocale(locale); window.Appearance.mode = theme; }",
        [locale, theme],
    )


def test_muted_topics_section_stays_hidden_when_no_topics_are_muted(
    app: AppHarness,
) -> None:
    _set_locale_and_theme(app)
    stub_check_ins(app, suppressed_topics=[])
    open_check_ins(app)

    expect(app.page.locator("#muted-topics-section")).to_be_hidden()
    expect(app.page.locator("#muted-topics .muted-topic-row")).to_have_count(0)


def test_muting_upcoming_topic_offers_undo_toast_that_unsuppresses_and_refreshes(
    app: AppHarness,
) -> None:
    _set_locale_and_theme(app)
    stub_check_ins(
        app,
        channels=[_channel(channel="check_in", enabled=True)],
        jobs=[
            _job(
                id="soon",
                state="pending",
                topic="work stress",
                due_at=_SOON,
                delivered_at=None,
            )
        ],
        suppressed_topics=[],
    )
    app.api["/api/proactivity/topics/suppress"] = {"topic": "work stress", "cancelled": 1}
    app.api["/api/proactivity/topics/unsuppress"] = {"topic": "work stress", "removed": True}
    open_check_ins(app)

    app.api["/api/proactivity/topics/suppressed"] = {"topics": ["work stress"]}
    app.api["/api/proactivity/jobs"] = {"jobs": []}
    with app.page.expect_request("**/api/proactivity/topics/suppress") as suppress_req:
        app.page.locator(".upcoming-mute").click()
    assert suppress_req.value.post_data_json == {"topic": "work stress"}

    toast_msg = app.page.locator(".toast .msg")
    undo_btn = app.page.locator(".toast .undo")
    expect(toast_msg).to_have_text("Got it. I won't bring up “work stress” first.")
    expect(undo_btn).to_be_visible()
    expect(undo_btn).to_have_text("Undo")
    expect(app.page.locator("#muted-topics-section")).to_be_visible()
    expect(app.page.locator("#muted-topics .muted-topic-name")).to_have_text(["work stress"])

    undo_box = undo_btn.bounding_box()
    assert undo_box is not None
    assert undo_box["height"] >= 44, undo_box

    app.api["/api/proactivity/topics/suppressed"] = {"topics": []}
    with app.page.expect_request("**/api/proactivity/topics/unsuppress") as undo_req:
        undo_btn.click()
    assert undo_req.value.post_data_json == {"topic": "work stress"}

    expect(toast_msg).to_have_text("“work stress” can come up in check-ins again.")
    expect(app.page.locator("#muted-topics-section")).to_be_hidden()


def test_muting_waiting_check_in_card_offers_undo_toast_that_unsuppresses(
    app: AppHarness,
) -> None:
    _set_locale_and_theme(app)
    stub_check_ins(app, messages=[_waiting_message(about="Running")], suppressed_topics=[])
    app.api["/api/proactivity/topics/suppress"] = {"topic": "Running", "cancelled": 1}
    app.api["/api/proactivity/topics/unsuppress"] = {"topic": "Running", "removed": True}
    app.api["/api/proactivity/in-app/m1/dismiss"] = {"dismissed": "m1"}
    open_check_ins(app)

    app.api["/api/proactivity/in-app"] = {"messages": [], "devices": 0}
    app.api["/api/proactivity/topics/suppressed"] = {"topics": ["Running"]}
    app.page.locator("#in-app-outreach .outreach-message").get_by_role(
        "button", name="Not this topic"
    ).click()

    expect(app.page.locator(".toast .msg")).to_have_text(
        "Got it. I won't bring up “Running” first."
    )
    undo_btn = app.page.locator(".toast .undo")
    expect(undo_btn).to_be_visible()
    expect(undo_btn).to_have_text("Undo")
    expect(app.page.locator("#muted-topics .muted-topic-name")).to_have_text(["Running"])

    app.api["/api/proactivity/topics/suppressed"] = {"topics": []}
    with app.page.expect_request("**/api/proactivity/topics/unsuppress") as undo_req:
        undo_btn.click()
    assert undo_req.value.post_data_json == {"topic": "Running"}

    expect(app.page.locator(".toast .msg")).to_have_text(
        "“Running” can come up in check-ins again."
    )
    expect(app.page.locator("#muted-topics-section")).to_be_hidden()


@pytest.mark.parametrize(
    ("locale", "heading", "allow_label", "unmuted_toast"),
    [
        ("en", "Muted topics", "Allow again", "“work stress” can come up in check-ins again."),
        (
            "es",
            "Temas silenciados",
            "Permitir de nuevo",
            "“work stress” puede volver a aparecer en los mensajes.",
        ),
        (
            "pt",
            "Temas silenciados",
            "Permitir novamente",
            "“work stress” pode voltar a aparecer nos check-ins.",
        ),
    ],
)
def test_muted_topics_list_translates_and_allows_topics_again(
    app: AppHarness,
    locale: str,
    heading: str,
    allow_label: str,
    unmuted_toast: str,
) -> None:
    _set_locale_and_theme(app, locale=locale, width=390)
    stub_check_ins(app, suppressed_topics=["work stress", "family"])
    app.api["/api/proactivity/topics/unsuppress"] = {"topic": "work stress", "removed": True}
    open_check_ins(app)

    expect(app.page.locator("#muted-topics-section")).to_be_visible()
    expect(app.page.locator("#muted-topics-heading")).to_have_text(heading)
    expect(app.page.locator("#muted-topics .muted-topic-name")).to_have_text(
        ["work stress", "family"]
    )
    buttons = app.page.locator("#muted-topics .muted-topic-allow")
    expect(buttons).to_have_text([allow_label, allow_label])
    expect(buttons.first).to_have_accessible_description("work stress")

    app.api["/api/proactivity/topics/suppressed"] = {"topics": ["family"]}
    with app.page.expect_request("**/api/proactivity/topics/unsuppress") as req:
        buttons.first.click()
    assert req.value.post_data_json == {"topic": "work stress"}

    expect(app.page.locator(".toast .msg")).to_have_text(unmuted_toast)
    expect(app.page.locator("#muted-topics .muted-topic-name")).to_have_text(["family"])

    # Removing the final topic hides the entire Muted topics block.
    app.api["/api/proactivity/topics/unsuppress"] = {"topic": "family", "removed": True}
    app.api["/api/proactivity/topics/suppressed"] = {"topics": []}
    app.page.locator("#muted-topics .muted-topic-allow").first.click()
    expect(app.page.locator("#muted-topics-section")).to_be_hidden()


def test_allowing_a_muted_topic_again_recovers_after_a_server_error(
    app: AppHarness,
) -> None:
    _set_locale_and_theme(app, locale="en", width=390)
    stub_check_ins(app, suppressed_topics=["work stress"])
    app.api["/api/proactivity/topics/unsuppress"] = {"topic": "work stress", "removed": True}
    open_check_ins(app)

    button = app.page.locator("#muted-topics .muted-topic-allow").first
    app.break_endpoint("/api/proactivity/topics/unsuppress", 500)
    button.click()
    expect(app.page.locator(".toast .msg")).to_have_text(
        app.page.evaluate("() => I18n.t('requestFailed')")
    )
    expect(button).to_be_enabled()

    app.repair_endpoint("/api/proactivity/topics/unsuppress")
    app.api["/api/proactivity/topics/suppressed"] = {"topics": []}
    with app.page.expect_request("**/api/proactivity/topics/unsuppress") as req:
        button.click()
    assert req.value.post_data_json == {"topic": "work stress"}

    expect(app.page.locator("#muted-topics-section")).to_be_hidden()
    expect(app.page.locator(".toast .msg")).to_have_text(
        "“work stress” can come up in check-ins again.", timeout=8000
    )


@pytest.mark.parametrize("width", [320, 390, 414])
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_muted_topics_layout_stays_contained_with_44px_targets_across_phone_widths_and_themes(
    app: AppHarness, width: int, theme: str
) -> None:
    _set_locale_and_theme(app, locale="pt", theme=theme, width=width)
    stub_check_ins(
        app,
        suppressed_topics=[
            "sleep",
            "a fairly long muted check-in topic about work deadlines and family boundaries",
        ],
    )
    open_check_ins(app)
    expect(app.page.locator("#muted-topics .muted-topic-row")).to_have_count(2)

    report = app.page.evaluate(
        """() => {
            const card = document.querySelector(".notification-settings");
            const section = document.getElementById("muted-topics-section");
            const heading = document.getElementById("muted-topics-heading");
            const rows = [...document.querySelectorAll("#muted-topics .muted-topic-row")];
            const cardBox = card.getBoundingClientRect();
            const sectionBox = section.getBoundingClientRect();
            const headBox = heading.getBoundingClientRect();
            const within = (child, parent) =>
                child.left >= parent.left - 1
                && child.right <= parent.right + 1
                && child.top >= parent.top - 1
                && child.bottom <= parent.bottom + 1
                && child.left >= 0
                && child.right <= window.innerWidth + 1;

            const problems = [];
            if (document.documentElement.scrollWidth > window.innerWidth + 1) {
                problems.push(`page overflow ${document.documentElement.scrollWidth} > ${window.innerWidth}`);
            }
            if (card.scrollWidth > card.clientWidth + 1) {
                problems.push(`card overflow ${card.scrollWidth} > ${card.clientWidth}`);
            }
            if (!within(sectionBox, cardBox)) problems.push("section outside card");
            if (!within(headBox, sectionBox)) problems.push("heading outside section");
            const cardBg = getComputedStyle(card).backgroundColor;
            for (const row of rows) {
                const rowBox = row.getBoundingClientRect();
                const name = row.querySelector(".muted-topic-name");
                const btn = row.querySelector(".muted-topic-allow");
                const nameBox = name.getBoundingClientRect();
                const btnBox = btn.getBoundingClientRect();
                if (!within(rowBox, sectionBox)) problems.push("row outside section");
                if (!within(nameBox, rowBox)) problems.push("name outside row");
                if (!within(btnBox, rowBox)) problems.push("button outside row");
                if (row.scrollWidth > row.clientWidth + 1) problems.push("row horizontal overflow");
                if (btn.scrollWidth > btn.clientWidth + 1) problems.push("button text overflow");
                if (btnBox.height < 44 || btnBox.width < 44) {
                    problems.push(`button too small: ${btnBox.width}x${btnBox.height}`);
                }
                if (getComputedStyle(name).color === cardBg) problems.push("invisible topic text");
                if (getComputedStyle(btn).color === getComputedStyle(btn).backgroundColor) {
                    problems.push("invisible button text");
                }
            }
            return { problems, theme: document.documentElement.dataset.theme || "dark" };
        }"""
    )
    assert report["theme"] == theme
    assert report["problems"] == [], report


def test_muted_topics_load_error_offers_retry_and_account_switch_clears_rows(
    app: AppHarness,
) -> None:
    _set_locale_and_theme(app)
    stub_check_ins(app, suppressed_topics=["sleep"])
    app.break_endpoint("/api/proactivity/topics/suppressed", 500)
    app.page.evaluate("() => { setWorkspaceVisible(true); MemorySurface.select('outreach'); }")

    retry = app.page.locator("#muted-topics button")
    expect(app.page.locator("#muted-topics-section")).to_be_visible()
    expect(retry).to_have_text("Try again")

    app.repair_endpoint("/api/proactivity/topics/suppressed")
    retry.click()
    expect(app.page.locator("#muted-topics .muted-topic-name")).to_have_text(["sleep"])

    cleared = app.page.evaluate(
        """() => {
            window.TherapyAccountGate = { accountId: undefined };
            document.dispatchEvent(new Event("therapy:account-changed"));
            return {
                hidden: document.getElementById("muted-topics-section").hidden,
                count: document.querySelectorAll("#muted-topics .muted-topic-row").length,
            };
        }"""
    )
    assert cleared == {"hidden": True, "count": 0}


def test_muted_topics_is_visible_on_notifications_screen_from_reflections(
    app: AppHarness,
) -> None:
    _set_locale_and_theme(app, locale="en", width=390)
    stub_check_ins(app, suppressed_topics=["work stress"])
    app.api["/api/proactivity/topics/unsuppress"] = {"topic": "work stress", "removed": True}
    app.page.evaluate("() => { setWorkspaceVisible(true); MemorySurface.select('outreach'); }")

    # On the Reflections tab itself, notification settings stay tucked behind the schedule button.
    expect(app.page.locator("#muted-topics-section")).to_be_hidden()
    app.page.locator("#reflections-schedule").click()

    expect(app.page.locator("#model-workspace")).to_have_attribute("data-view", "notifications")
    expect(app.page.locator("#muted-topics-section")).to_be_visible()
    expect(app.page.locator("#muted-topics .muted-topic-name")).to_have_text(["work stress"])

    app.api["/api/proactivity/topics/suppressed"] = {"topics": []}
    app.page.locator("#muted-topics .muted-topic-allow").first.click()
    expect(app.page.locator("#muted-topics-section")).to_be_hidden()

